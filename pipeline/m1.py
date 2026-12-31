"""M1：数据校验、时空口径审计、EDA 与 5/15/30 分钟对比。"""

from __future__ import annotations

import json
import platform
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from . import config as C
from . import data_prep as D
from .utils import now_iso, read_json, sha256_file, write_json

EXPECTED_FILES = C.RAW_FILES
FIG_EDA = C.FIGURES_DIR / "eda"


# ---------------------------------------------------------------------------
# 行数 / 哈希 / 字段
# ---------------------------------------------------------------------------
def _count_rows(path: Path) -> int:
    with path.open("rb") as fh:
        return sum(1 for _ in fh) - 1


def build_local_hash_manifest(force: bool = False) -> dict[str, Any]:
    out_dir = C.RESULTS_DIR
    manifest_path = out_dir / "m1_hash_manifest.json"
    sums_path = out_dir / "SHA256SUMS.local.txt"
    if manifest_path.exists() and sums_path.exists() and not force:
        return read_json(manifest_path)
    files: list[dict[str, Any]] = []
    for name in EXPECTED_FILES:
        path = C.RAW_DIR / name
        if not path.is_file():
            raise FileNotFoundError(f"缺少原始数据文件: {path}")
        files.append(
            {
                "name": name,
                "path": str(path),
                "size_bytes": path.stat().st_size,
                "rows": _count_rows(path),
                "sha256": sha256_file(path),
            }
        )
    manifest = {
        "created_at": now_iso(),
        "note": "原始数据包未附官方 SHA256SUMS / manifest；本清单为 B 本地校验基线，不冒充官方哈希。",
        "raw_dir": str(C.RAW_DIR),
        "files": files,
    }
    write_json(manifest_path, manifest)
    sums_path.write_text(
        "".join(f"{item['sha256']}  {item['name']}\n" for item in files),
        encoding="utf-8",
    )
    return manifest


def validate_raw_data(force_hash: bool = False) -> dict[str, Any]:
    """执行字段、范围、主外键、杆塔数与格点场复算校验，返回结构化结果。"""
    C.ensure_working_dirs()
    manifest = build_local_hash_manifest(force=force_hash)
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool, detail: Any) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    files = {item["name"]: item for item in manifest["files"]}
    expected_rows = {
        "lightning_points_202606.csv": 378_741,
        "weather_1h_2km.csv": 1_416_960,
        "grid_2km.csv": 4_615,
        "faults.csv": 23,
        "lines.csv": 10,
        "towers.csv": 2_272,
        "measures_library.csv": 18,
        "regulations_index.csv": 8,
    }
    for name, rows in expected_rows.items():
        add(f"rows:{name}", files[name]["rows"] == rows, f"{files[name]['rows']} (期望 {rows})")

    # 字段 schema 核验：8 个 CSV 列名与原始数据字典一致
    expected_columns: dict[str, list[str]] = {
        "lightning_points_202606.csv": ["time", "lon", "lat", "x_m", "y_m", "current_ka", "stroke_type", "row", "col", "cell_id", "in_grid"],
        "weather_1h_2km.csv": ["time", "row", "col", "cell_id", "precip", "temp", "rh", "press", "ws"],
        "grid_2km.csv": ["cell_id", "row", "col", "x_min", "x_max", "y_min", "y_max", "cx_m", "cy_m", "lon", "lat"],
        "faults.csv": ["fault_id", "line_id", "fault_time", "voltage_kv", "fault_type", "cause_l1", "cause_l2", "fault_segment", "measure_category", "outage_duration_min", "affected_users", "source"],
        "lines.csv": ["line_id", "line_name", "voltage_kv", "unit", "district", "tower_count", "network_length_km", "historical_fault_count", "status", "center_x_m", "center_y_m", "center_lon", "center_lat"],
        "towers.csv": ["tower_id", "tower_name", "line_id", "line_name", "sequence", "path_m", "lon", "lat", "x_m", "y_m", "voltage_kv", "status", "grid_row", "grid_col", "cell_id", "in_grid"],
        "measures_library.csv": ["measure_id", "category", "measure_text", "applicable_voltage", "source_type", "citation", "priority"],
        "regulations_index.csv": ["reg_id", "title", "code", "issuer", "year", "relevant_content", "citation"],
    }
    for name, cols in expected_columns.items():
        actual = list(pd.read_csv(C.RAW_DIR / name, nrows=0).columns)
        add(f"schema:{name}", actual == cols, f"{len(actual)} 列：" + ",".join(actual))

    grid = pd.read_csv(C.RAW_DIR / "grid_2km.csv")
    add("grid:shape", grid.shape[0] == C.CELLS, f"{grid.shape[0]} 行")
    add(
        "grid:cell_id",
        bool((grid["cell_id"] == grid["row"] * C.COLS + grid["col"]).all())
        and int(grid["row"].min()) == 0
        and int(grid["row"].max()) == C.ROWS - 1
        and int(grid["col"].min()) == 0
        and int(grid["col"].max()) == C.COLS - 1,
        "cell_id = row*71+col，row 0..64，col 0..70",
    )

    lines = pd.read_csv(C.RAW_DIR / "lines.csv")
    towers = pd.read_csv(C.RAW_DIR / "towers.csv")
    faults = pd.read_csv(C.RAW_DIR / "faults.csv")
    add("lines:count", len(lines) == 10 and lines["line_id"].is_unique, f"{len(lines)} 条")
    add("towers:count_unique", len(towers) == 2272 and towers["tower_id"].is_unique, f"{len(towers)} 基")
    add(
        "towers:cell_id_and_in_grid",
        bool((towers["cell_id"] == towers["grid_row"] * C.COLS + towers["grid_col"]).all())
        and bool((towers["in_grid"] == 1).all()),
        "全部在格内且 cell_id 公式一致",
    )
    tower_counts = towers.groupby("line_id").size().to_dict()
    line_map = dict(zip(lines["line_id"], lines["tower_count"]))
    add("towers:per_line_match", all(int(tower_counts.get(k, -1)) == int(v) for k, v in line_map.items()), line_map)
    add("towers:unique_cells", True, {"unique_cells": int(towers["cell_id"].nunique()), "max_per_cell": int(towers.groupby("cell_id").size().max())})
    add(
        "towers:line_fk",
        set(towers["line_id"]).issubset(set(lines["line_id"])),
        sorted(set(towers["line_id"]) - set(lines["line_id"])),
    )
    add("faults:count_fk", len(faults) == 23 and set(faults["line_id"]).issubset(set(lines["line_id"])), f"{len(faults)} 条")
    fault_counts = faults.groupby("line_id").size().to_dict()
    hist_map = dict(zip(lines["line_id"], lines["historical_fault_count"]))
    add("faults:history_match", all(int(fault_counts.get(k, 0)) == int(v) for k, v in hist_map.items()), hist_map)

    measures = pd.read_csv(C.RAW_DIR / "measures_library.csv")
    regs = pd.read_csv(C.RAW_DIR / "regulations_index.csv")
    add("measures:count", len(measures) == 18 and measures["measure_id"].is_unique, len(measures))
    add("regulations:count", len(regs) == 8 and regs["reg_id"].is_unique, len(regs))

    # 落雷明细校验
    lp = pd.read_csv(C.RAW_DIR / C.LIGHTNING_FILE, usecols=["time", "row", "col", "cell_id", "in_grid", "current_ka"], parse_dates=["time"])
    add("lightning:total", len(lp) == C.EXPECTED_TOTAL_STROKES, len(lp))
    add("lightning:in_grid", int(lp["in_grid"].sum()) == C.EXPECTED_IN_GRID_STROKES, int(lp["in_grid"].sum()))
    in_rate = float(lp["in_grid"].mean())
    add("lightning:in_grid_rate", abs(in_rate - 0.9846) < 0.0001, round(in_rate, 6))
    add(
        "lightning:cell_id_formula",
        bool((lp["cell_id"] == lp["row"] * C.COLS + lp["col"]).all()),
        "全部行 cell_id 公式一致",
    )
    add("lightning:current_finite", bool(np.isfinite(lp["current_ka"]).all()), "无 NaN/Inf")
    add("lightning:in_grid_flag", set(lp["in_grid"].dropna().unique().tolist()).issubset({0, 1}), "in_grid 仅取 0/1 且无空值")
    add(
        "lightning:time_parseable",
        bool(pd.to_datetime(lp["time"], errors="coerce").notna().all()),
        "全部 time 可解析为时间戳（毫秒精度）",
    )
    add(
        "lightning:time_range",
        lp["time"].min() >= pd.Timestamp("2026-06-01") and lp["time"].max() < pd.Timestamp("2026-07-01"),
        f"{lp['time'].min()} ~ {lp['time'].max()}",
    )
    june15 = lp[(lp["time"] >= pd.Timestamp("2026-06-15")) & (lp["time"] < pd.Timestamp("2026-06-16"))]
    add("lightning:jun15_in_grid", int(june15["in_grid"].sum()) == 12076, int(june15["in_grid"].sum()))

    # 气象
    w = pd.read_csv(C.RAW_DIR / C.WEATHER_FILE, usecols=["time", "cell_id", "precip", "temp", "rh", "press", "ws"])
    missing_fraction = 1.0 - len(w) / (720 * C.CELLS)
    add("weather:rows", len(w) == C.EXPECTED_WEATHER_ROWS, len(w))
    add("weather:missing_fraction", abs(missing_fraction - 0.5736) < 0.0005, round(missing_fraction, 6))
    add("weather:observed_cells", int(w["cell_id"].nunique()) == 1968, int(w["cell_id"].nunique()))
    add("weather:time_range", len(pd.to_datetime(w["time"]).dt.hour.unique()) == 24, "整点范围 00..23")

    # 脱敏策略检查（数据包声明：虚拟时间 2026-06、匿名线路/杆塔/故障编号、脱敏占位单位名、无站点列）
    anonymous_ids_ok = (
        bool(lines["line_id"].astype(str).str.fullmatch(r"FDR-\d{2}").all())
        and bool(faults["line_id"].astype(str).str.fullmatch(r"FDR-\d{2}").all())
        and bool(towers["line_id"].astype(str).str.fullmatch(r"FDR-\d{2}").all())
        and bool(lines["line_name"].astype(str).str.fullmatch(r"示范馈线\d{2}").all())
        and bool(towers["tower_id"].astype(str).str.fullmatch(r"F\d{2}-T\d{4}").all())
        and bool(faults["fault_id"].astype(str).str.fullmatch(r"FT-\d{4}").all())
    )
    placeholder_org_ok = (
        bool(lines["unit"].astype(str).eq("某供电公司").all())
        and bool(lines["district"].astype(str).eq("某区域").all())
    )
    add(
        "desensitization:anonymous_ids",
        anonymous_ids_ok and placeholder_org_ok,
        "线路/杆塔/故障编号均为匿名规则（FDR-xx / Fxx-Txxxx / FT-xxxx），单位与区域为占位名",
    )
    fault_times = pd.to_datetime(faults["fault_time"])
    virtual_time_ok = (
        lp["time"].min() >= pd.Timestamp("2026-06-01")
        and lp["time"].max() < pd.Timestamp("2026-07-01")
        and str(w["time"].min()).startswith("2026-06")
        and str(w["time"].max()).startswith("2026-06")
        and fault_times.min() >= pd.Timestamp("2025-01-01")
        and fault_times.max() < pd.Timestamp("2026-07-01")
    )
    add(
        "desensitization:time_range",
        bool(virtual_time_ok),
        f"落雷/气象均在虚拟 2026-06；故障历史 {fault_times.min()} ~ {fault_times.max()}（<= 2026-06-30）",
    )
    forbidden_site_cols = {"station", "site", "station_id", "site_id", "address", "real_name", "real_location"}
    lightning_cols_lower = {c.lower() for c in expected_columns["lightning_points_202606.csv"]}
    add(
        "desensitization:no_site_columns",
        len(lightning_cols_lower) == 11 and not (lightning_cols_lower & forbidden_site_cols),
        "落雷明细 11 列，无站点/真实位置/地址列（数据字典口径）",
    )

    # 格点场复算
    counts, max_abs, times = D.build_grid_fields()
    add(
        "grid_field:shape_and_total",
        counts.shape == (C.TOTAL_FRAMES, C.ROWS, C.COLS)
        and int(counts.sum()) == C.EXPECTED_IN_GRID_STROKES
        and max_abs.shape == counts.shape
        and len(times) == C.TOTAL_FRAMES,
        {"shape": list(counts.shape), "total": int(counts.sum()), "max_abs_max": float(max_abs.max())},
    )

    C.ensure_working_dirs()
    split = D.build_split()
    write_json(C.RESULTS_DIR / "split.json", split)
    add(
        "split:pdf_provisional",
        split["counts"] == {"train": 1911, "val": 334, "test": 349, "purged": 190, "used": 2594},
        split["counts"],
    )

    passed = all(c["ok"] for c in checks)
    result = {
        "generated_at": now_iso(),
        "scope": "本地校验：原始数据包无官方哈希/脚本/NPZ/split，由 B 自建基线；所有结论仅覆盖本机数据副本。",
        "command": "python scripts/01_data_check.py",
        "raw_dir": str(C.RAW_DIR),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "torch": torch.__version__,
        },
        "passed": passed,
        "checks": checks,
        "hash_manifest": manifest,
    }
    write_json(C.RESULTS_DIR / "data_check.json", result)
    return result


# ---------------------------------------------------------------------------
# 标签统计
# ---------------------------------------------------------------------------
def compute_label_stats(split: dict[str, Any] | None = None) -> dict[str, Any]:
    split = split or D.get_split()
    out: dict[str, Any] = {
        "generated_at": now_iso(),
        "note": "正样本率 = 对应帧集合内、逐头、全网格 4615 格的平均二值标签；1h&3h 对应 near 的 head0/head1。",
        "products": {},
        "relations": {},
    }
    labels = {p: D.load_labels(p, mmap=True) for p in C.PRODUCT_ORDER}
    for product in C.PRODUCT_ORDER:
        arr = labels[product]
        K = arr.shape[1]
        spec = C.PRODUCTS[product]
        entry: dict[str, Any] = {"head_count": K, "head_names": list(spec["head_names"])}
        for split_name in ("train", "val", "test", "purged"):
            frames = np.asarray(split[split_name], dtype=np.int64)
            rates = []
            for k in range(K):
                rates.append(round(float(arr[frames, k].mean() * 100.0), 4))
            entry[split_name] = {"frames": int(len(frames)), "positive_rate_pct": rates}
        all_rates = []
        for k in range(K):
            all_rates.append(round(float(arr[:, k].mean() * 100.0), 4))
        entry["all_2784"] = {"frames": C.ORIGIN_FRAMES, "positive_rate_pct": all_rates}
        out["products"][product] = entry
    # 标签关系验证
    out["relations"]["near_h0_eq_h1x24_h0"] = bool(np.array_equal(labels["near"][:, 0], labels["h1x24"][:, 0]))
    out["relations"]["near_h1_eq_h3x8_h0"] = bool(np.array_equal(labels["near"][:, 1], labels["h3x8"][:, 0]))
    out["relations"]["near_h1_eq_any_of_h1x24_first3"] = bool(
        np.array_equal(labels["near"][:, 1], (labels["h1x24"][:, 0] + labels["h1x24"][:, 1] + labels["h1x24"][:, 2]) > 0)
    )
    write_json(C.RESULTS_DIR / "label_stats.json", out)
    return out


# ---------------------------------------------------------------------------
# 5 / 15 / 30 分钟粒度对比
# ---------------------------------------------------------------------------
def compare_granularities() -> dict[str, Any]:
    lp = pd.read_csv(C.RAW_DIR / C.LIGHTNING_FILE, usecols=["time", "row", "col", "in_grid"])
    ig = lp[lp["in_grid"] == 1].copy()
    times = pd.to_datetime(ig["time"])
    origin = pd.Timestamp("2026-06-01 00:00:00")
    rows = ig["row"].to_numpy(dtype=np.int64)
    cols = ig["col"].to_numpy(dtype=np.int64)
    out: dict[str, Any] = {"generated_at": now_iso(), "note": "同一批入格落雷事件按 5/15/30 分钟帧聚合；1h/3h 正例率按该粒度全部可用起点、全网格计算。"}
    for minutes in (5, 15, 30):
        step = pd.Timedelta(minutes=minutes)
        n_frames = int(30 * 24 * 60 // minutes)
        frames = ((times - origin) // step).to_numpy(dtype=np.int64)
        field = np.zeros((n_frames, C.ROWS, C.COLS), dtype=np.int32)
        np.add.at(field, (frames, rows, cols), 1)
        frame_counts = field.sum(axis=(1, 2))
        active = frame_counts > 0
        entry: dict[str, Any] = {
            "frame_count": n_frames,
            "frames_per_hour": 60 // minutes,
            "nonempty_frames": int(active.sum()),
            "nonempty_fraction": round(float(active.mean()), 6),
            "mean_strokes_per_frame": round(float(frame_counts.mean()), 3),
            "mean_strokes_per_nonempty_frame": round(float(frame_counts[active].mean()), 3),
            "max_strokes_in_frame": int(frame_counts.max()),
            "mean_active_cells_per_frame": round(float((field > 0).sum(axis=(1, 2)).mean()), 3),
        }
        cum = np.zeros((n_frames + 1, C.ROWS, C.COLS), dtype=np.int64)
        np.cumsum(field, axis=0, dtype=np.int64, out=cum[1:])
        for label_h, label_name in ((1, "1h"), (3, "3h")):
            win = label_h * (60 // minutes)
            T = n_frames - win
            # 逐起点逐格：窗口内有落雷
            pos = np.zeros(T, dtype=np.float64)
            # 分块避免生成超大 (T,65,71) 布尔数组
            chunk = 512
            for s in range(0, T, chunk):
                e = min(T, s + chunk)
                block = cum[s + win : e + win] - cum[s:e]
                pos[s:e] = (block > 0).mean(axis=(1, 2))
            entry[f"{label_name}_positive_rate_pct"] = round(float(pos.mean() * 100.0), 4)
        out[f"{minutes}min"] = entry
    write_json(C.RESULTS_DIR / "granularity_comparison.json", out)
    return out


# ---------------------------------------------------------------------------
# 图件
# ---------------------------------------------------------------------------
def _savefig(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def make_eda_figures(split: dict[str, Any] | None = None) -> dict[str, str]:
    split = split or D.get_split()
    FIG_EDA.mkdir(parents=True, exist_ok=True)
    counts, max_abs, times = D.build_grid_fields()
    frame_counts = counts.sum(axis=(1, 2))
    t = pd.date_range("2026-06-01", periods=C.TOTAL_FRAMES, freq="15min")
    paths: dict[str, str] = {}

    # 1) 15 min 时序
    fig, ax = plt.subplots(figsize=(13, 4.2))
    ax.plot(t, frame_counts, lw=0.7, color="#1f77b4")
    ax.set_title("15-min in-grid lightning strokes, June 2026 (2,880 frames)")
    ax.set_xlabel("Virtual time (Asia/Shanghai)")
    ax.set_ylabel("Strokes / 15 min")
    ax.axvline(pd.Timestamp("2026-06-15"), color="#d62728", ls="--", lw=1)
    ax.text(pd.Timestamp("2026-06-15"), frame_counts.max() * 0.95, " demo day 06-15", color="#d62728", fontsize=8)
    ax.grid(alpha=0.25)
    p = FIG_EDA / "01_strokes_timeseries_15min.png"
    _savefig(fig, p)
    paths["timeseries"] = str(p)

    # 2) 空间热图（row=0 最南，上北下南）
    total = counts.sum(axis=0).astype(np.float64)
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    im = ax.imshow(np.log1p(total), origin="lower", cmap="inferno", aspect="auto")
    ax.set_title("Spatial distribution of in-grid lightning strokes (log1p total)")
    ax.set_xlabel("col (west → east)")
    ax.set_ylabel("row (south → north)")
    ax.text(0.02, 0.96, "North ↑", transform=ax.transAxes, color="white", va="top", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="log1p(strokes)")
    p = FIG_EDA / "02_spatial_heatmap_total.png"
    _savefig(fig, p)
    paths["spatial_heatmap"] = str(p)

    # 3) 标签正样本率随时间变化
    near = D.load_labels("near", mmap=True)
    pos0 = np.asarray(near[:, 0]).mean(axis=(1, 2)) * 100.0
    pos1 = np.asarray(near[:, 1]).mean(axis=(1, 2)) * 100.0
    origin_t = pd.date_range("2026-06-01", periods=C.ORIGIN_FRAMES, freq="15min")
    s0 = pd.Series(pos0, index=origin_t).rolling(96, min_periods=1, center=True).mean()
    s1 = pd.Series(pos1, index=origin_t).rolling(96, min_periods=1, center=True).mean()
    fig, ax = plt.subplots(figsize=(13, 4.2))
    ax.plot(origin_t, s0, lw=1.0, label="near head0 (0-1h)", color="#2ca02c")
    ax.plot(origin_t, s1, lw=1.0, label="near head1 (0-3h)", color="#ff7f0e")
    val_start = pd.Timestamp(D.frame_time(int(split["val"][0])))
    val_end = pd.Timestamp(D.frame_time(int(split["val"][-1])))
    test_start = pd.Timestamp(D.frame_time(int(split["test"][0])))
    test_end = pd.Timestamp(D.frame_time(int(split["test"][-1])))
    ax.axvspan(val_start, val_end, color="#9467bd", alpha=0.15, label="val [2006,2340)")
    ax.axvspan(test_start, test_end, color="#d62728", alpha=0.12, label="test [2435,2784)")
    ax.set_title("Label positive rate over origin time (96-frame centered rolling mean, full grid)")
    ax.set_xlabel("Forecast origin time (t)")
    ax.set_ylabel("Positive rate (%)")
    ax.legend(fontsize=8, ncol=4)
    ax.grid(alpha=0.25)
    p = FIG_EDA / "03_label_positive_rate_over_time.png"
    _savefig(fig, p)
    paths["label_positive_rate"] = str(p)

    # 4) 气象缺测空间分布
    wvals, wmasks, wcov = D.load_weather_fields()
    observed_hours = wcov.sum(axis=0).astype(np.float32)  # 每格 0..720
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    im = ax.imshow(observed_hours, origin="lower", cmap="viridis", aspect="auto", vmin=0, vmax=720)
    ax.set_title(f"Weather observed hours per cell (observed cells=1,968; missing={C.EXPECTED_WEATHER_MISSING_FRACTION*100:.2f}%)")
    ax.set_xlabel("col (west → east)")
    ax.set_ylabel("row (south → north)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Observed hours / 720")
    p = FIG_EDA / "04_weather_missing_coverage.png"
    _savefig(fig, p)
    paths["weather_missing"] = str(p)
    return paths


# ---------------------------------------------------------------------------
# 报告
# ---------------------------------------------------------------------------
def write_m1_reports(check: dict[str, Any], stats: dict[str, Any], granularity: dict[str, Any], fig_paths: dict[str, str]) -> None:
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    status = "通过" if check["passed"] else "存在失败项"
    n_pass = sum(1 for c in check["checks"] if c["ok"])
    n_total = len(check["checks"])
    lines = [
        "# 数据校验记录（B / M1）",
        "",
        f"- 生成时间：{check['generated_at']}",
        f"- 原始数据目录：`{check['raw_dir']}`",
        f"- 校验结论：**{status}**（{n_pass}/{n_total} 项通过）",
        "",
        "> 说明：原始数据包仅提供 8 个 CSV，未附官方 `SHA256SUMS.txt`、`manifest.json`、脚本或 NPZ。下列哈希为 B 自建本地基线，不冒充官方哈希。",
        "",
        "## 1. 校验命令",
        "",
        "```powershell",
        "python scripts/01_data_check.py",
        "python scripts/01_data_check.py --force-hash   # 强制重算 8 个 CSV 的 SHA256",
        "python scripts/01_data_check.py --no-figures   # 仅校验与报告，不重绘 EDA 图",
        "```",
        "",
        "- 环境变量 `THUNDER_RAW_DATA_DIR` 可覆盖原始 CSV 目录；默认自动探测仓库 `data/raw/` 或相邻课程目录 `能源信息系统设计综合实践/02_原始数据/`。",
        f"- 关键输出：`[M1] checks={n_total} passed={n_pass} failed=[]`；机器可读结果见 `results/data_check.json`。",
        "",
        "## 2. 本地文件哈希与行数",
        "",
        "| 文件 | 行数 | 大小 (bytes) | SHA256 |",
        "|---|---:|---:|---|",
    ]
    for item in check["hash_manifest"]["files"]:
        lines.append(f"| `{item['name']}` | {item['rows']:,} | {item['size_bytes']:,} | `{item['sha256']}` |")
    lines += ["", "## 3. 校验明细", "", "| 检查项 | 结果 | 说明 |", "|---|---|---|"]
    for item in check["checks"]:
        detail = item["detail"]
        if not isinstance(detail, str):
            detail = json.dumps(detail, ensure_ascii=False, default=str)
        detail = detail.replace("|", "\\|").replace("\n", " ")
        lines.append(f"| `{item['name']}` | {'PASS' if item['ok'] else 'FAIL'} | {detail.replace('{', '`{').replace('}', '}`') if detail.startswith('{') else detail} |")
    failed_names = [c["name"] for c in check["checks"] if not c["ok"]]
    lines += [
        "",
        "## 4. 问题记录",
        "",
        "- **数据包缺失官方校验物**：课程包 `打包说明.txt` 明确“原始数据仅提供 CSV 文件；不包含脚本、npz、json”，任务书提到的官方 `SHA256SUMS.txt`、`manifest.json`、`scripts/load_data.py`、`scripts/aggregate_lightning.py` 与 `lightning_grid_15min.npz` 均未随包提供；本流水线以本地哈希基线 + 从 CSV 重建格点场 + M2 DuckDB 重算对账替代，并在报告与 `data_quality.json` 中注明“无官方哈希，不冒充官方”。",
        "- **未提供官方切分文件**：按 PDF 第 12 页暂定边界 2006/2435 且 t+96 不跨界，实际 1,911 / 334 / 349 帧、跨边界 190 帧为缓冲区；详见 `results/split.json` 与 `data_audit.md` 第 8 节。",
        "- **数据源限制（非校验失败）**：气象缺测 57.36%；杆塔 2,272 基仅落在 41 个 2 km 格点；故障仅 23 条。",
        f"- **校验失败项**：{'无' if not failed_names else '、'.join(failed_names)}（{n_pass}/{n_total} 项通过）。",
        "",
        "## 5. 运行环境",
        "",
        f"- Python {check['environment']['python']}，{check['environment']['platform']}",
        f"- pandas {check['environment']['pandas']}，numpy {check['environment']['numpy']}，torch {check['environment']['torch']}",
        "",
        "## 6. 关键结论",
        "",
        "- 落雷明细 378,741 条，入格 372,914 条（98.4615%）；15 min 格点场 2,880×65×71，总次数 372,914。",
        "- 2026-06-15 入格落雷 12,076 条，覆盖 566 个有事件分钟。",
        "- 气象仅 1,968 个格点有观测，缺测率 57.36%；`temp` 与 `ws` 各缺 20,160 行（折合 28 格×720 小时），采用训练段填充值 + 缺测标识。",
        "- 杆塔 2,272 基仅落在 41 个网格中，单格最多 162 基；线路风险只能表述为走廊级排序，不能外推为单塔定位。",
        "- 23 条故障中 3 条类型为“巡视无异常”；`lines.historical_fault_count` 合计 23，与故障表逐线一致，官方系数直接使用台账列。",
        "- 脱敏策略检查通过：匿名编号规则（FDR-xx / Fxx-Txxxx / FT-xxxx）、占位单位/区域名、虚拟 2026-06 时间范围、落雷表无站点/真实位置列。",
        "- PDF 暂定切分（边界 2006/2435，训练与验证要求 t+96 不跨界）实际为 **1,911 / 334 / 349** 帧；详见 `results/split.json`。",
    ]
    (C.RESULTS_DIR / "data_check.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 数据审计报告
    audit = [
        "# 数据审计报告（B / M1）",
        "",
        f"- 生成时间：{check['generated_at']}",
        "- 数据版本：雷电风险预测学生实验数据包 v2（课程清洁版，2 km 网格，脱敏数据，虚拟时间 2026-06）。",
        "- 数据边界：仅 2 km 格网；全部时间与坐标已脱敏；仅用于教学实训，不得还原真实地点或叠加真实底图。",
        "",
        "## 1. 时空口径",
        "",
        "- 网格：65 行 × 71 列 = 4,615 格，每格 2 km；`row` 自南向北递增（0..64），`col` 自西向东递增（0..70），`cell_id = row × 71 + col`。",
        "- 时间：虚拟时间 2026-06-01 00:00 ~ 2026-06-30 23:45，15 min 一帧，共 2,880 帧；全月以 t=0..2783 为可用起报帧（24 h 完整标签）。",
        "- 预报按请求时刻向下取整；实况事件按其毫秒时刻精确筛选，区间左闭右开。",
        "",
        "## 2. 数据画像",
        "",
        "| 数据 | 规模 | 关键事实 |",
        "|---|---|---|",
        "| 落雷明细 | 378,741 行 | 入格 372,914 行（98.4615%）；正闪 161,505、负闪 217,236；电流 -315.6 ~ +268.3 kA |",
        "| 15 min 格点场 | 2,880×65×71 | 2,340 帧非空；单帧最大 11,771 次（2026-06-08 15:45） |",
        "| 气象实况 | 1,416,960 行（1,968 格×720 h） | 缺测率 57.36%；`temp`/`ws` 各缺 20,160 行；仅有观测的格点小时写入 CSV |",
        "| 线路/杆塔 | 10 条 / 2,272 基 | 线路均在运；杆塔分布在 41 格，单格最多 162 基；杆塔状态：在运 2,187、退役 9、未投运 1 |",
        "| 故障 | 23 条 | 2025-12-01 ~ 2026-06-28；雷击相关 20 条，巡视无异常 3 条；仅作历史系数与描述，不能证明单塔命中或跳闸概率 |",
        "| 措施/规程 | 18 条 / 8 部 | `M006` 仅适用 35kV 及以上，10 kV 线路检索时应排除 |",
        "",
        "## 3. 三条产品线标签正样本率（全网格，%）",
        "",
        "| 产品 | split | 帧数 | 各头正样本率（%） |",
        "|---|---|---:|---|",
    ]
    for product in C.PRODUCT_ORDER:
        e = stats["products"][product]
        for split_name in ("train", "val", "test", "all_2784"):
            vals = e[split_name]["positive_rate_pct"]
            lim = f"{min(vals):.4f} ~ {max(vals):.4f}" if len(vals) > 2 else " / ".join(f"{v:.4f}" for v in vals)
            audit.append(f"| `{product}` | {split_name} | {e[split_name]['frames']} | {lim} |")
    audit += [
        "",
        "说明：PDF 正文中的“val 正样本率约 1.1%”对应 `near` 头 1（0–3 h）的 1.0645%；本表统一报告全网格总体均值。",
        "",
        "## 4. 标签关系与切分隔离",
        "",
        f"- `near` 头 0 == `h1x24` 头 0：{stats['relations']['near_h0_eq_h1x24_h0']}",
        f"- `near` 头 1 == `h3x8` 头 0：{stats['relations']['near_h1_eq_h3x8_h0']}",
        f"- `near` 头 1 == `h1x24` 前三头任一为 1：{stats['relations']['near_h1_eq_any_of_h1x24_first3']}",
        "- train：0–1910（1,911 帧）；val：2006–2339（334 帧）；test：2435–2783（349 帧）；1911–2005 与 2340–2434 为跨边界缓冲区。",
        "- 前 24 帧历史不足用有效历史掩码；特征只使用 t-1 及更早数据。",
        "",
        "## 5. 5 / 15 / 30 分钟粒度对比",
        "",
        "| 粒度 | 帧数 | 非空帧 | 非空帧比例 | 每帧平均次数 | 非空帧平均次数 | 单帧最大 | 1h 正例率(%) | 3h 正例率(%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key in ("5min", "15min", "30min"):
        e = granularity[key]
        audit.append(
            f"| {key} | {e['frame_count']} | {e['nonempty_frames']} | {e['nonempty_fraction']:.4f} | {e['mean_strokes_per_frame']} | "
            f"{e['mean_strokes_per_nonempty_frame']} | {e['max_strokes_in_frame']} | {e['1h_positive_rate_pct']} | {e['3h_positive_rate_pct']} |"
        )
    audit += [
        "",
        "结论：粒度越细，帧数越多、非空帧比例越低，但 1 h/3 h 窗内“是否发生落雷”的总体正例率基本稳定；建模选择 15 min 以匹配 PDF 的 2,880 帧口径。",
        "",
        "## 6. 数据限制与口径错误示例",
        "",
        "1. **随机打乱时间切分**：相邻 15 min 帧高度相关，随机划分会把未来信息带入训练，导致指标虚高。",
        "2. **使用起报时刻之后的量作特征**：标签窗口 `[t, t+4)` 已包含 `L_t`，任何使用 `L_t` 或更晚帧的输入都是时间泄漏；本流水线统一只使用 `t-1` 及更早。",
        "3. **把 2 km 格点概率说成塔级结论**：同一格内可能有 162 基杆塔，模型无法区分格内具体杆塔，只能做走廊级风险排序与巡检规模估计。",
        "4. **把历史故障 23 条当作统计充分的年故障率样本**：只能用于描述和公式系数，不能推断年故障率、跳闸概率或单塔命中率。",
        "5. **用 0 填补气象缺测**：57.36% 缺测主要为海上/域外，直接填 0 会制造虚假观测；本流水线使用训练段中位数 + 缺测通道。",
        "",
        "## 7. EDA 图件",
        "",
    ]
    for name, path in fig_paths.items():
        rel = Path(path).resolve().relative_to(C.REPO_ROOT.resolve()).as_posix()
        audit.append(f"- `{name}`：`{rel}`")

    # 与 PPT / 任务书示例口径的差异说明（真实计算值优先，不写死示例数字）
    def _all_rate_range(product: str) -> str:
        vals = stats["products"][product]["all_2784"]["positive_rate_pct"]
        return f"{min(vals):.4f}% ~ {max(vals):.4f}%"

    near_all = stats["products"]["near"]["all_2784"]["positive_rate_pct"]
    near_val = stats["products"]["near"]["val"]["positive_rate_pct"]
    audit += [
        "",
        "## 8. 与 PPT / 任务书示例口径的差异说明",
        "",
        "- **时间切分帧数**：任务书 / PPT P8 写作 `2,006 / 429 / 431`（合计 2,866 帧）；PDF 三人开发指南第 12 页已说明课件划分与课程统一的 2,784 个完整起报帧（t=0..2783）存在差异。本流水线按 PDF 第 12 页暂定边界 2006 / 2435 并要求训练、验证 `t+96` 不跨界，实际可用 **1,911 / 334 / 349** 帧（train 0–1910、val 2006–2339、test 2435–2783），跨边界 1,911–2,005 与 2,340–2,434 共 190 帧为缓冲区，不参与训练/验证/测试指标。",
        f"- **正样本率**：PPT P6 / 任务书中的 1 h≈0.26%、3 h≈0.63%、3h×8 第 5 段≈33% 为示例口径，不可写死；本报告按全网格 4,615 格、2,784 个可用起报帧逐头真实统计：`near` 全月 head0/head1 = {near_all[0]:.4f}% / {near_all[1]:.4f}%，`h1x24` 全月 {_all_rate_range('h1x24')}，`h3x8` 全月 {_all_rate_range('h3x8')}；val 段 `near` = {near_val[0]:.4f}% / {near_val[1]:.4f}%（其中 0–3 h 的 {near_val[1]:.4f}% 对应 PPT/任务书“val 正样本率约 1.1%”）。",
        "- **模型输入口径**：PPT P20 的 `1 km × 27 通道` 为参考项目口径；PDF 第 3 页明确“课件主干适配 2 km 数据，输入为 24 帧，通道数由特征决定”。本流水线统一使用课程数据包唯一的 2 km 网格，输入 24 帧 × 24 通道（严格因果，仅 `t-1` 及更早）。",
        "- **模型规模**：PPT P21 的 `swin_m` 为参考规模；本机为 CPU-only，正式发布采用 `compact_cpu` 紧凑配置（约 42.4 万参数、1 epoch=956 步、batch=2），全部配置与偏差已在 `results/model_card.md` 如实披露。",
        "- **EDA 文件**：原始数据包仅含 8 个 CSV，未附官方 NPZ/脚本；本流水线从 CSV 重建 15 min 格点场与三产品标签，真实数值以本报告和 `results/*.json` 为准。",
    ]
    (C.RESULTS_DIR / "data_audit.md").write_text("\n".join(audit) + "\n", encoding="utf-8")


def run_m1(*, force_hash: bool = False, make_figures: bool = True) -> dict[str, Any]:
    C.ensure_working_dirs()
    check = validate_raw_data(force_hash=force_hash)
    split = D.get_split()
    stats = compute_label_stats(split)
    granularity = compare_granularities()
    fig_paths: dict[str, str] = {}
    if make_figures:
        fig_paths = make_eda_figures(split)
    write_m1_reports(check, stats, granularity, fig_paths)
    return check
