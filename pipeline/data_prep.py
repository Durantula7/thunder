"""B 数据准备：网格场、气象张量、标签、切分、严格因果特征与 Dataset。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.ndimage import convolve

from . import config as C
from .utils import read_json, write_json

ORIGIN = pd.Timestamp("2026-06-01 00:00:00")
FRAME_DELTA = pd.Timedelta(minutes=C.FRAME_MINUTES)
WEATHER_ELEMENTS: tuple[str, ...] = ("precip", "temp", "rh", "press", "ws")


# ---------------------------------------------------------------------------
# 基础时空工具
# ---------------------------------------------------------------------------
def frame_time(frame_idx: int) -> str:
    if not (0 <= frame_idx < C.TOTAL_FRAMES):
        raise ValueError(f"frame_idx={frame_idx} 超出 0..{C.TOTAL_FRAMES - 1}")
    return (ORIGIN + frame_idx * FRAME_DELTA).strftime("%Y-%m-%d %H:%M:%S")


def frame_times() -> np.ndarray:
    return np.array([frame_time(i) for i in range(C.TOTAL_FRAMES)], dtype="<U19")


def origin_day(frame_idx: int) -> str:
    return frame_time(frame_idx)[:10]


# ---------------------------------------------------------------------------
# 切分
# ---------------------------------------------------------------------------
def build_split() -> dict[str, Any]:
    """PDF 暂定切分：2006/2435 为界，训练与验证要求 t+96 不跨界。"""
    train = list(range(0, C.TRAIN_BOUNDARY - C.FRAMES_PER_DAY + 1))  # 0..1910, 1911
    val = list(range(C.TRAIN_BOUNDARY, C.VAL_BOUNDARY - C.FRAMES_PER_DAY + 1))  # 2006..2339, 334
    test = list(range(C.VAL_BOUNDARY, C.ORIGIN_FRAMES))  # 2435..2783, 349
    used = set(train) | set(val) | set(test)
    purged = [t for t in range(C.ORIGIN_FRAMES) if t not in used]
    split = {
        "schema": "b-split-v1",
        "basis": "PDF p.12 provisional split; boundaries 2006/2435; train/val require t+96 not crossing boundary",
        "full_origin_frames": C.ORIGIN_FRAMES,
        "train_boundary": C.TRAIN_BOUNDARY,
        "val_boundary": C.VAL_BOUNDARY,
        "train": train,
        "val": val,
        "test": test,
        "purged": purged,
        "counts": {"train": len(train), "val": len(val), "test": len(test), "purged": len(purged), "used": len(used)},
        "ranges": {
            "train": [train[0], train[-1]],
            "val": [val[0], val[-1]],
            "test": [test[0], test[-1]],
            "purged": [[C.TRAIN_END + 1, C.TRAIN_BOUNDARY - 1], [C.VAL_END + 1, C.VAL_BOUNDARY - 1]],
        },
        "history_mask_frames": C.HISTORY_MASK_FRAMES,
        "time_ranges": {
            "train": [frame_time(train[0]), frame_time(train[-1])],
            "val": [frame_time(val[0]), frame_time(val[-1])],
            "test": [frame_time(test[0]), frame_time(test[-1])],
        },
    }
    return split


def get_split(path: Path | None = None) -> dict[str, Any]:
    p = path or (C.RESULTS_DIR / "split.json")
    if p.exists():
        return read_json(p)
    split = build_split()
    write_json(p, split)
    return split


# ---------------------------------------------------------------------------
# 15 分钟格点场
# ---------------------------------------------------------------------------
def grid_fields_path() -> Path:
    return C.PROCESSED_DIR / "lightning_grid_15min.npz"


def build_grid_fields(force: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """从落雷 CSV 重建 2880×65×71 的次数场与最大绝对电流场（仅 in_grid=1）。"""
    path = grid_fields_path()
    if path.exists() and not force:
        data = np.load(path, allow_pickle=False)
        return data["counts"], data["max_abs_ka"], data["frame_times"]

    C.ensure_working_dirs()
    csv_path = C.RAW_DIR / C.LIGHTNING_FILE
    df = pd.read_csv(
        csv_path,
        usecols=["time", "row", "col", "in_grid", "current_ka"],
        parse_dates=["time"],
    )
    ig = df[df["in_grid"] == 1].copy()
    delta = (ig["time"] - ORIGIN) // FRAME_DELTA
    frames = delta.to_numpy(dtype=np.int64)
    rows = ig["row"].to_numpy(dtype=np.int64)
    cols = ig["col"].to_numpy(dtype=np.int64)
    abs_ka = np.abs(ig["current_ka"].to_numpy(dtype=np.float32))
    if frames.min() < 0 or frames.max() >= C.TOTAL_FRAMES:
        raise ValueError("落雷事件帧号越界")
    if rows.min() < 0 or rows.max() >= C.ROWS or cols.min() < 0 or cols.max() >= C.COLS:
        raise ValueError("落雷格点越界")

    counts = np.zeros((C.TOTAL_FRAMES, C.ROWS, C.COLS), dtype=np.int32)
    np.add.at(counts, (frames, rows, cols), 1)
    max_abs = np.zeros((C.TOTAL_FRAMES, C.ROWS, C.COLS), dtype=np.float32)
    np.maximum.at(max_abs, (frames, rows, cols), abs_ka)
    times = frame_times()
    np.savez_compressed(path, counts=counts, max_abs_ka=max_abs, frame_times=times)
    return counts, max_abs, times


# ---------------------------------------------------------------------------
# 标签
# ---------------------------------------------------------------------------
def labels_dir() -> Path:
    return C.PROCESSED_DIR / "labels"


def labels_path(product: str) -> Path:
    return labels_dir() / f"{product}.npy"


def _cumulative_counts(counts: np.ndarray) -> np.ndarray:
    cum = np.zeros((counts.shape[0] + 1, counts.shape[1], counts.shape[2]), dtype=np.int64)
    np.cumsum(counts, axis=0, dtype=np.int64, out=cum[1:])
    return cum


def compute_labels_for_product(
    counts: np.ndarray,
    product: str,
    *,
    out_path: Path | None = None,
    cum: np.ndarray | None = None,
) -> np.ndarray:
    """按 PDF 口径生成 [T=2784, K, 65, 71] uint8 标签。

    h1x24: 头 h 覆盖 [t+4h, t+4h+4)
    h3x8 : 头 h 覆盖 [t+12h, t+12h+12)
    near : 头 0 覆盖 [t,t+4)；头 1 覆盖 [t,t+12)
    """
    spec = C.PRODUCTS[product]
    windows: Sequence[tuple[int, int]] = spec["windows"]  # type: ignore[assignment]
    T = C.ORIGIN_FRAMES
    cum_ = _cumulative_counts(counts) if cum is None else cum
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        labels = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.uint8, shape=(T, len(windows), C.ROWS, C.COLS))
    else:
        labels = np.empty((T, len(windows), C.ROWS, C.COLS), dtype=np.uint8)
    for k, (offset, width) in enumerate(windows):
        if T - 1 + offset + width > C.TOTAL_FRAMES:
            raise ValueError(f"{product} 头 {k} 的标签窗超出 2880 帧")
        block_sum = cum_[offset + width : offset + width + T] - cum_[offset : offset + T]
        labels[:, k] = (block_sum > 0).astype(np.uint8)
    if isinstance(labels, np.memmap):
        labels.flush()
    return labels


def build_all_labels(force: bool = False) -> dict[str, Path]:
    labels_dir().mkdir(parents=True, exist_ok=True)
    if all(labels_path(p).exists() for p in C.PRODUCT_ORDER) and not force:
        return {p: labels_path(p) for p in C.PRODUCT_ORDER}
    counts, _, _ = build_grid_fields()
    cum = _cumulative_counts(counts)
    for product in C.PRODUCT_ORDER:
        compute_labels_for_product(counts, product, out_path=labels_path(product), cum=cum)
    return {p: labels_path(p) for p in C.PRODUCT_ORDER}


def load_labels(product: str, mmap: bool = True) -> np.ndarray:
    path = labels_path(product)
    if not path.exists():
        build_all_labels()
    return np.load(path, mmap_mode="r" if mmap else None)


# ---------------------------------------------------------------------------
# 气象张量：缺测掩码 + 训练段填充/标准化
# ---------------------------------------------------------------------------
def weather_fields_path() -> Path:
    return C.PROCESSED_DIR / "weather_fields.npz"


def weather_stats_path() -> Path:
    return C.PROCESSED_DIR / "weather_stats.json"


def build_weather_fields(force: bool = False) -> dict[str, Any]:
    path = weather_fields_path()
    stats_path = weather_stats_path()
    if path.exists() and stats_path.exists() and not force:
        return read_json(stats_path)

    C.ensure_working_dirs()
    w = pd.read_csv(
        C.RAW_DIR / C.WEATHER_FILE,
        usecols=["time", "row", "col", "cell_id", *WEATHER_ELEMENTS],
        parse_dates=["time"],
    )
    hours = ((w["time"] - ORIGIN) // pd.Timedelta(hours=1)).to_numpy(dtype=np.int64)
    cells = w["cell_id"].to_numpy(dtype=np.int64)
    raw = np.full((720, len(WEATHER_ELEMENTS), C.ROWS, C.COLS), np.nan, dtype=np.float32)
    rr, cc = np.divmod(cells, C.COLS)
    for e_idx, name in enumerate(WEATHER_ELEMENTS):
        raw[hours, e_idx, rr, cc] = w[name].to_numpy(dtype=np.float32)
    mask = np.isfinite(raw)

    # 训练段对应的气象小时：t=0..1910 -> h=t//4-1，最大 476；只使用 h<=476 的观测拟合统计量
    max_train_t = C.TRAIN_END
    max_train_hour = max_train_t // 4 - 1
    stats: dict[str, Any] = {
        "fit_period": {"train_origin_frames": [0, C.TRAIN_END], "weather_hours": [0, max_train_hour]},
        "elements": {},
        "note": "填充与标准化参数只使用训练段对应的小时；缺测另用掩码通道表示。",
    }
    values = np.zeros_like(raw, dtype=np.float32)
    for e_idx, name in enumerate(WEATHER_ELEMENTS):
        train_slice = raw[: max_train_hour + 1, e_idx][mask[: max_train_hour + 1, e_idx]]
        train_slice = train_slice[np.isfinite(train_slice)]
        fill = float(np.median(train_slice))
        mean = float(np.mean(train_slice))
        std = float(np.std(train_slice))
        if not np.isfinite(std) or std < 1e-6:
            std = 1.0
        filled = np.where(mask[:, e_idx], raw[:, e_idx], fill)
        values[:, e_idx] = ((filled - mean) / std).astype(np.float32)
        stats["elements"][name] = {
            "fill_median": round(fill, 6),
            "train_mean": round(mean, 6),
            "train_std": round(std, 6),
            "observed": int(mask[:, e_idx].sum()),
            "missing": int((~mask[:, e_idx]).sum()),
        }

    coverage = mask.any(axis=1)
    np.savez_compressed(path, values=values, masks=mask.astype(np.uint8), coverage=coverage.astype(np.uint8))
    stats["weather_rows"] = int(len(w))
    stats["grid_hours_total"] = 720 * C.CELLS
    stats["observed_grid_hours"] = int(coverage.sum())
    stats["missing_fraction"] = round(1.0 - float(coverage.sum()) / (720 * C.CELLS), 6)
    stats["observed_cells"] = int(coverage.any(axis=0).sum())
    write_json(stats_path, stats)
    return stats


def load_weather_fields() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not weather_fields_path().exists():
        build_weather_fields()
    d = np.load(weather_fields_path(), allow_pickle=False)
    return d["values"], d["masks"].astype(bool), d["coverage"].astype(bool)


# ---------------------------------------------------------------------------
# 特征构建与 Dataset
# ---------------------------------------------------------------------------
def _disk_kernel(radius: int) -> np.ndarray:
    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    return ((yy * yy + xx * xx) <= radius * radius).astype(np.float32)


@dataclass
class FeatureResources:
    counts: np.ndarray  # (2880,65,71) int32
    max_abs: np.ndarray  # (2880,65,71) float32
    cum: np.ndarray  # (2881,65,71) int64
    weather_values: np.ndarray  # (720,5,65,71) float32, standardized
    weather_masks: np.ndarray  # (720,5,65,71) bool
    weather_coverage: np.ndarray  # (720,65,71) bool
    labels: np.ndarray  # (2784,K,65,71) uint8 memmap


def make_resources(product: str) -> FeatureResources:
    counts, max_abs, _ = build_grid_fields()
    weather_values, weather_masks, weather_coverage = load_weather_fields()
    labels = load_labels(product, mmap=True)
    return FeatureResources(
        counts=counts,
        max_abs=max_abs,
        cum=_cumulative_counts(counts),
        weather_values=weather_values,
        weather_masks=weather_masks,
        weather_coverage=weather_coverage,
        labels=labels,
    )


FEATURE_NAMES_V1: tuple[str, ...] = (
    "count_15m",
    "max_abs_ka",
    "roll_1h",
    "roll_3h",
    "roll_6h",
    "nb3_1h",
    "nb5_1h",
    "active_ratio",
    "cum_10km_1h",
    "history_valid",
    "weather_precip",
    "weather_temp",
    "weather_rh",
    "weather_press",
    "weather_ws",
    "weather_missing_precip",
    "weather_missing_temp",
    "weather_missing_rh",
    "weather_missing_press",
    "weather_missing_ws",
    "weather_coverage",
    "norm_row",
    "norm_col",
    "center_distance",
)
# PPT P20/P21 的 27 通道参考输入：在已校验的 24 个因果特征上增加 3 个
# 严格只使用 t-1 及更早帧的特征，适配 2 km 课程数据。
FEATURE_NAMES_V2: tuple[str, ...] = FEATURE_NAMES_V1 + (
    "max_abs_ka_roll_6h",
    "cum_10km_3h",
    "trend_1h_vs_prev_1h",
)
FEATURE_CHANNELS_V1: int = len(FEATURE_NAMES_V1)
FEATURE_CHANNELS_V2: int = len(FEATURE_NAMES_V2)

_ROW_NORM = np.arange(C.ROWS, dtype=np.float32)[:, None] / (C.ROWS - 1)
_COL_NORM = np.arange(C.COLS, dtype=np.float32)[None, :] / (C.COLS - 1)
_CR = (C.ROWS - 1) / 2.0
_CC = (C.COLS - 1) / 2.0
_YY, _XX = np.mgrid[0:C.ROWS, 0:C.COLS].astype(np.float32)
_DIST_CENTER = (np.sqrt(((_YY - _CR) / _CR) ** 2 + ((_XX - _CC) / _CC) ** 2) / np.sqrt(2.0)).astype(np.float32)
_K3 = np.ones((3, 3), dtype=np.float32)
_K5 = np.ones((5, 5), dtype=np.float32)
_KDISK5 = _disk_kernel(5)


def _rolling_from_cum(cum: np.ndarray, fs: np.ndarray, width: int) -> np.ndarray:
    """对历史帧数组 fs 计算每个 f 的截至 f（含 f）的近 width 帧累计，f<0 返回 0。"""
    out = np.zeros((len(fs), C.ROWS, C.COLS), dtype=np.float32)
    valid = fs >= 0
    if valid.any():
        fv = fs[valid]
        lo = np.maximum(0, fv - (width - 1))
        out[valid] = (cum[fv + 1] - cum[lo]).astype(np.float32)
    return out


def build_feature_sample(
    resources: FeatureResources,
    t: int,
    *,
    feature_set: str = "v1_24",
) -> np.ndarray:
    """构建起报帧 t 的因果特征。

    - ``v1_24``：历史 24 通道（旧正式发布版本使用，保持完全不变）；
    - ``v2_27``：在 24 通道后追加 3 个只依赖 t-1 及更早帧的特征，对齐
      PPT P20/P21 的 27 通道参考输入；仍是课程 2 km 网格。

    通道顺序（v1）：
      0 count_15m(log1p)  1 max_abs_ka/100  2 roll_1h(log1p)  3 roll_3h(log1p)  4 roll_6h(log1p)
      5 nb3_1h(log1p)     6 nb5_1h(log1p)   7 active_ratio    8 cum_10km_1h(log1p)  9 history_valid
      10..14 weather 5 要素（训练段标准化后填充值）
      15..19 weather 缺测标识
      20 cover           21 norm_row        22 norm_col       23 center_distance
    v2 追加：
      24 max_abs_ka_roll_6h/100
      25 cum_10km_3h(log1p)
      26 trend_1h_vs_prev_1h = log1p(最近1h) - log1p(再前1h)
    """
    if feature_set not in ("v1_24", "v2_27"):
        raise ValueError(f"未知 feature_set: {feature_set}")
    if not (0 <= t < C.ORIGIN_FRAMES):
        raise ValueError(f"起报帧越界: {t}")

    x = np.zeros((C.HISTORY_FRAMES, C.FEATURE_CHANNELS, C.ROWS, C.COLS), dtype=np.float32)
    fs = np.arange(t - C.HISTORY_FRAMES, t, dtype=np.int64)
    valid = fs >= 0
    idx = np.clip(fs, 0, C.TOTAL_FRAMES - 1)

    counts_f = resources.counts[idx].astype(np.float32)
    counts_f[~valid] = 0.0
    x[:, 0] = np.log1p(counts_f)

    max_f = resources.max_abs[idx].astype(np.float32) / 100.0
    max_f[~valid] = 0.0
    x[:, 1] = max_f

    x[:, 2] = np.log1p(_rolling_from_cum(resources.cum, fs, 4))
    x[:, 3] = np.log1p(_rolling_from_cum(resources.cum, fs, 12))
    x[:, 4] = np.log1p(_rolling_from_cum(resources.cum, fs, 24))

    # 原点静态特征（全部来自 t-4..t-1 或更早）
    lo = max(0, t - 4)
    origin_1h = (resources.cum[t] - resources.cum[lo]).astype(np.float32)
    nb3 = convolve(origin_1h, _K3, mode="constant", cval=0.0)
    nb5 = convolve(origin_1h, _K5, mode="constant", cval=0.0)
    cum10 = convolve(origin_1h, _KDISK5, mode="constant", cval=0.0)
    active_ratio = float((origin_1h > 0).mean())
    history_valid = float(min(t, C.HISTORY_FRAMES)) / float(C.HISTORY_FRAMES)

    static = np.zeros((C.FEATURE_CHANNELS - 5, C.ROWS, C.COLS), dtype=np.float32)
    static[0] = np.log1p(nb3)
    static[1] = np.log1p(nb5)
    static[2] = active_ratio
    static[3] = np.log1p(cum10)
    static[4] = history_valid

    h = t // 4 - 1  # t 之前最近的完整整点小时
    if h >= 0:
        static[5:10] = resources.weather_values[h]
        static[10:15] = resources.weather_masks[h].astype(np.float32)
        static[15] = resources.weather_coverage[h].astype(np.float32)
    # 否则保持 0：填充后值用 0? 为了不把缺测伪装为训练均值，改写入训练中位数标准化后的值
    # 当 h<0 时所有要素均缺测，mask 应置 1；值通道保持 0（模块内仍由 mask 标识缺测）
    if h < 0:
        static[10:15] = 1.0
    static[16] = _ROW_NORM
    static[17] = _COL_NORM
    static[18] = _DIST_CENTER

    x[:, 5:, :, :] = static[None, :, :, :]
    if feature_set == "v1_24":
        return x

    # v2 的 3 个特征：起点均严格早于 t，不读取 frames[t:] 的任何数据。
    extra = np.zeros((C.HISTORY_FRAMES, 3, C.ROWS, C.COLS), dtype=np.float32)
    if t > 0:
        # 24: 过去 6h（t-24..t-1）逐格最大绝对电流
        extra[:, 0] = resources.max_abs[max(0, t - 24) : t].max(axis=0)[None, :, :] / 100.0
        # 25: 过去 3h（t-12..t-1）10 km 邻域累计次数
        lo3 = max(0, t - 12)
        origin_3h = (resources.cum[t] - resources.cum[lo3]).astype(np.float32)
        cum10_3h = convolve(origin_3h, _KDISK5, mode="constant", cval=0.0)
        extra[:, 1] = np.log1p(cum10_3h)[None, :, :]
        # 26: 最近 1h 相比再前 1h 的 log 计数趋势（仍全部是 t 之前）
        lo4 = max(0, t - 4)
        lo8 = max(0, t - 8)
        recent = (resources.cum[t] - resources.cum[lo4]).astype(np.float32)
        previous = (resources.cum[lo4] - resources.cum[lo8]).astype(np.float32)
        extra[:, 2] = (np.log1p(recent) - np.log1p(previous))[None, :, :]
    return np.concatenate([x, extra], axis=1)


class LightningRiskDataset:
    """按起报帧访问的 Dataset：返回 (x[24,24,65,71], y[K,65,71])。"""

    def __init__(self, resources: FeatureResources, frame_ids: Iterable[int]) -> None:
        self.resources = resources
        self.frame_ids = [int(t) for t in frame_ids]

    def __len__(self) -> int:
        return len(self.frame_ids)

    def __getitem__(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        t = self.frame_ids[i]
        x = build_feature_sample(self.resources, t)
        y = np.asarray(self.resources.labels[t], dtype=np.float32)
        return x, y
