"""Validate B's immutable daily arrays and resolve frames via manifest row numbers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from thunder.data import require, signature
from thunder.exceptions import DataNotReadyError, ThunderError
from thunder.grid_utils import HEAD_COUNTS


def _close_memmap(array: np.ndarray | None) -> None:
    if isinstance(array, np.memmap):
        mm = getattr(array, "_mmap", None)
        if mm is not None:
            mm.close()


@dataclass(frozen=True)
class ProductDay:
    metadata: dict
    methods: tuple[str, ...]
    predictions: np.ndarray
    labels: np.ndarray | None
    valid_rows: frozenset[int]
    pred_stamp: tuple
    label_stamp: tuple | None

    def intact(self, labels=False):
        array = self.labels if labels else self.predictions
        stamp = self.label_stamp if labels else self.pred_stamp
        try:
            return array is not None and signature(Path(array.filename)) == stamp
        except OSError:
            return False

    def close(self) -> None:
        _close_memmap(self.predictions)
        _close_memmap(self.labels)


def _array(path, shape, dtype):
    require(path.is_file(), f"{path.parent.name}/{path.name} 缺失。")
    stamp = signature(path)
    arr = np.load(path, allow_pickle=False, mmap_mode="r")
    require(isinstance(arr, np.memmap), f"{path.name} 应为未压缩日数组。")
    require(arr.shape == shape and arr.dtype == dtype, f"{path.parent.name}/{path.name} 形状或类型不符。")
    return arr, stamp


def _day(root: Path, item: dict, fixture: bool):
    product, day, frames = item["product"], item["date"], item["frame_ids"]
    require(product in HEAD_COUNTS and isinstance(frames, list) and frames, "产品或帧清单无效。")
    stamp = date.fromisoformat(day)
    require(
        str(stamp) == day and stamp.year == 2026 and stamp.month == 6 and stamp.day <= 29,
        "预测日期须在 2026 年 6 月 1–29 日。",
    )
    base = (stamp.day - 1) * 96
    require(
        all(type(x) is int and base <= x < base + 96 for x in frames)
        and frames == sorted(set(frames))
        and (fixture or len(frames) == 96),
        "帧号重复、无序、跨日或缺帧。",
    )
    k = HEAD_COUNTS[product]
    thresholds, method = item["thresholds"], item["calibration"]
    require(
        isinstance(thresholds, list)
        and len(thresholds) == k
        and all(type(t) in (float, int) and math.isfinite(t) and 0 <= t <= 1 for t in thresholds),
        "逐头阈值不完整或非法。",
    )
    methods = tuple(method[9:].split(",")) if method.startswith("per_head:") else (method,) * k
    require(len(methods) == k and all(x in {"platt", "isotonic"} for x in methods), "校准方式不完整或未知。")
    require(isinstance(item["model_version"], str) and item["model_version"].strip(), "缺少模型版本。")
    shape = (len(frames), k, 65, 71)
    suffix = Path(product) / f"{day}.npy"
    predictions, pred_stamp = _array(root / "predictions" / suffix, shape, np.float32)
    try:
        for block in range(0, len(frames), 8):
            data = predictions[block : block + 8]
            require(0 <= data.min() and data.max() <= 1, "预测概率包含非有限数或越界值。")
    except Exception:
        _close_memmap(predictions)
        raise
    labels = None
    try:
        labels, label_stamp = _array(root / "labels" / suffix, shape, np.uint8)
        valid_rows = frozenset(np.flatnonzero(labels.max(axis=(1, 2, 3)) <= 1).tolist())
    except (OSError, ValueError, EOFError, ThunderError, TypeError, BadZipFile, OverflowError):
        _close_memmap(labels)
        labels, label_stamp, valid_rows = None, None, frozenset()
    metadata = {
        key: item[key]
        for key in ("product", "date", "frame_ids", "thresholds", "model_version", "calibration")
    }
    return ProductDay(metadata, methods, predictions, labels, valid_rows, pred_stamp, label_stamp)


class ArrayIndex:
    def __init__(self, root=None, manifest=None, fixture=False):
        self.days: dict[tuple[str, str], ProductDay] = {}
        self.rows: dict[tuple[str, int], tuple[ProductDay, int]] = {}
        self.models = {}
        if manifest is None:
            return
        try:
            for item in manifest["products"]:
                product = item["product"]
                key = (product, item["date"])
                require(key not in self.days, "产品日期条目重复。")
                day = self.days[key] = _day(root, item, fixture)
                model = (item["model_version"], day.methods, item["thresholds"])
                require(
                    self.models.setdefault(product, model) == model,
                    "同一产品的模型、校准方法或阈值跨日不一致。",
                )
                meta = manifest.get("model_versions", {}).get(product)
                if meta is not None:
                    require(
                        model == (meta["model_version"], tuple(meta["calibration_methods"]), meta["thresholds"]),
                        "产品发布记录与模型索引不一致。",
                    )
                for i, frame in enumerate(item["frame_ids"]):
                    self.rows[product, frame] = (day, i)
            require(self.days and (fixture or len(self.days) == 87), "正式包须覆盖三个产品各 29 日。")
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        self.rows.clear()
        days = list(self.days.values())
        self.days.clear()
        for day in days:
            day.close()

    @property
    def complete_labels(self):
        return all(
            len(day.valid_rows) == len(day.metadata["frame_ids"]) and day.intact(True)
            for day in self.days.values()
        )

    def lookup(self, product: str, frame_id: int):
        entry = self.rows.get((product, frame_id))
        if entry is None:
            raise DataNotReadyError("该产品在此起报帧没有已发布的预测，可查询实况或改选可用时刻。")
        day, row = entry
        if not day.intact():
            raise DataNotReadyError("该日预测文件已变更或损坏，已隔离。")
        return day, row
