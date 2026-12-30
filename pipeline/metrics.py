"""二分类检验指标、阈值扫描、概率校准与可靠性统计。

指标口径与 PDF 第 10 页 / 任务书一致：
POD = TP/(TP+FN), FAR = FP/(TP+FP), CSI = TP/(TP+FN+FP), HSS 扣除随机命中。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score


def compute_binary_metrics(tp: int, fp: int, fn: int, tn: int) -> dict[str, float | int]:
    tp, fp, fn, tn = int(tp), int(fp), int(fn), int(tn)
    if min(tp, fp, fn, tn) < 0:
        raise ValueError("混淆矩阵计数不能为负数")
    pod = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    far = fp / (tp + fp) if (tp + fp) > 0 else 0.0
    csi = tp / (tp + fn + fp) if (tp + fn + fp) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    num = 2.0 * (tp * tn - fn * fp)
    den = (tp + fn) * (fn + tn) + (tp + fp) * (fp + tn)
    hss = num / den if den > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "pod": round(float(pod), 6),
        "far": round(float(far), 6),
        "csi": round(float(csi), 6),
        "hss": round(float(hss), 6),
        "precision": round(float(precision), 6),
    }


def confusion_at_threshold(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict[str, float | int]:
    y = np.asarray(y_true, dtype=bool).ravel()
    p = np.asarray(probs, dtype=np.float64).ravel()
    pred = p >= float(threshold)
    tp = int(np.sum(pred & y))
    fp = int(np.sum(pred & ~y))
    fn = int(np.sum(~pred & y))
    tn = int(np.sum(~pred & ~y))
    m = compute_binary_metrics(tp, fp, fn, tn)
    m["threshold"] = round(float(threshold), 6)
    m["samples"] = int(y.size)
    return m


def brier_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.asarray(probs, dtype=np.float64).ravel()
    return float(np.mean((p - y) ** 2)) if y.size else 0.0


def expected_calibration_error(
    y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15
) -> tuple[float, list[dict[str, float | int]]]:
    """等宽分箱 ECE；返回 (ece, 可靠性图分箱明细)。"""
    y = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.asarray(probs, dtype=np.float64).ravel()
    if y.size == 0:
        return 0.0, []
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, float | int]] = []
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        count = int(mask.sum())
        if count == 0:
            bins.append({"lo": float(lo), "hi": float(hi), "count": 0, "confidence": None, "accuracy": None})
            continue
        conf = float(p[mask].mean())
        acc = float(y[mask].mean())
        ece += (count / y.size) * abs(acc - conf)
        bins.append(
            {
                "lo": float(lo),
                "hi": float(hi),
                "count": count,
                "confidence": round(conf, 6),
                "accuracy": round(acc, 6),
            }
        )
    return float(ece), bins


def pr_auc(y_true: np.ndarray, probs: np.ndarray) -> float | None:
    y = np.asarray(y_true, dtype=np.int8).ravel()
    if y.size == 0 or y.min() == y.max():
        return None
    p = np.asarray(probs, dtype=np.float32).ravel()
    return float(average_precision_score(y, p))


def select_csi_threshold(y_true: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    """在给定（验证）数据上精确扫描所有唯一概率阈值，取 CSI 最大。

    并列规则：CSI 最大 → HSS 最大 → 阈值更接近 0.5 → 阈值更小。
    只允许传入验证段数据；test 禁止调用本函数选阈值。
    """
    y = np.asarray(y_true, dtype=bool).ravel()
    p = np.asarray(probs, dtype=np.float64).ravel()
    if y.size == 0:
        raise ValueError("阈值扫描输入为空")
    order = np.argsort(p, kind="mergesort")
    ps = p[order]
    ys = y[order]
    n = ps.size
    total_pos = int(ys.sum())

    # 每个唯一阈值的起始下标（预测 >= ps[idx]）
    starts = np.r_[0, np.flatnonzero(ps[1:] != ps[:-1]) + 1].astype(np.int64)
    thresholds = ps[starts]
    prefix_pos = np.r_[0, np.cumsum(ys, dtype=np.int64)]
    neg_prefix = np.arange(n + 1, dtype=np.int64) - prefix_pos

    pred_pos = n - starts
    tp = total_pos - prefix_pos[starts]
    fp = pred_pos - tp
    fn = total_pos - tp
    total_neg = n - total_pos
    tn = total_neg - fp

    den_csi = tp + fn + fp
    csi = np.divide(tp, den_csi, out=np.zeros_like(tp, dtype=np.float64), where=den_csi > 0)
    den_hss = (tp + fn) * (fn + tn) + (tp + fp) * (fp + tn)
    hss = np.divide(
        2.0 * (tp * tn - fn * fp),
        den_hss,
        out=np.zeros_like(tp, dtype=np.float64),
        where=den_hss > 0,
    )
    # 只在阈值落在 (0, 1] 且至少预测一个正例时选择，避免“全预测正”在极少数数据上占优
    valid = (thresholds > 0.0) & (thresholds <= 1.0) & (pred_pos > 0)
    if not valid.any():
        valid = np.ones_like(thresholds, dtype=bool)
    candidates = np.flatnonzero(valid)

    # 排序索引：CSI 降序、HSS 降序、|t-0.5| 升序、threshold 升序
    cand_thr = thresholds[candidates]
    order_idx = np.lexsort(
        (
            cand_thr,
            np.abs(cand_thr - 0.5),
            -hss[candidates],
            -csi[candidates],
        )
    )
    best = int(candidates[order_idx[0]])
    thr = float(thresholds[best])
    m = compute_binary_metrics(int(tp[best]), int(fp[best]), int(fn[best]), int(tn[best]))
    return {
        "threshold": round(thr, 6),
        "selection_metric": "csi_val",
        "val_metrics": m,
        "candidates_scanned": int(thresholds.size),
        "tie_break": "CSI desc, HSS desc, |thr-0.5| asc, thr asc",
    }


class ProbabilityCalibrator:
    """Platt（logit 空间逻辑回归）或 isotonic 保序回归。"""

    def __init__(self, method: str) -> None:
        if method not in {"platt", "isotonic", "none"}:
            raise ValueError(f"未知校准方法: {method}")
        self.method = method
        self.model: Any = None
        self._constant: float | None = None

    @staticmethod
    def _logit(p: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        return np.log(p / (1.0 - p)).reshape(-1, 1)

    def fit(self, y_true: np.ndarray, probs: np.ndarray) -> "ProbabilityCalibrator":
        y = np.asarray(y_true, dtype=np.int32).ravel()
        p = np.asarray(probs, dtype=np.float64).ravel()
        if self.method == "none":
            return self
        if y.size == 0:
            raise ValueError("校准器拟合输入为空")
        if y.min() == y.max():
            # 验证段全为正或全为负时无法拟合；退化为常数映射并记录
            self._constant = float(y.mean())
            return self
        if self.method == "platt":
            clf = LogisticRegression(solver="lbfgs", C=1.0, max_iter=200)
            clf.fit(self._logit(p), y)
            self.model = clf
        else:
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            iso.fit(p, y)
            self.model = iso
        return self

    def predict(self, probs: np.ndarray) -> np.ndarray:
        p = np.asarray(probs, dtype=np.float64)
        if self.method == "none":
            return p.astype(np.float32)
        if self._constant is not None:
            return np.full(p.shape, self._constant, dtype=np.float32)
        flat = p.ravel()
        if self.method == "platt":
            z = self.model.decision_function(self._logit(flat))
            out = 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))
        else:
            out = self.model.predict(flat)
        return np.clip(out, 0.0, 1.0).reshape(p.shape).astype(np.float32)

    def state_dict(self) -> dict[str, Any]:
        state: dict[str, Any] = {"method": self.method}
        if self._constant is not None:
            state["constant"] = self._constant
        if self.method == "platt" and self.model is not None:
            state["coef"] = self.model.coef_.ravel().tolist()
            state["intercept"] = float(self.model.intercept_[0])
        if self.method == "isotonic" and self.model is not None:
            state["n_knots"] = int(len(self.model.X_thresholds_))
            state["x_range"] = [
                float(np.min(self.model.X_thresholds_)),
                float(np.max(self.model.X_thresholds_)),
            ]
        return state


def subsample_flat(y_true: np.ndarray, probs: np.ndarray, max_samples: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true).ravel()
    p = np.asarray(probs).ravel()
    if y.size <= max_samples:
        return y, p
    rng = np.random.default_rng(seed)
    idx = rng.choice(y.size, size=max_samples, replace=False)
    return y[idx], p[idx]


def evaluate_flat(
    y_true: np.ndarray,
    probs: np.ndarray,
    *,
    threshold: float,
    n_bins: int = 15,
) -> dict[str, Any]:
    """计算一组逐格概率的核心指标（不依赖阈值）。"""
    cm = confusion_at_threshold(y_true, probs, threshold)
    y = np.asarray(y_true).ravel()
    p = np.asarray(probs).ravel()
    brier = brier_score(y, p)
    ece, bins = expected_calibration_error(y, p, n_bins=n_bins)
    out: dict[str, Any] = dict(cm)
    out.update(
        {
            "pr_auc": pr_auc(y, p),
            "brier": round(float(brier), 6),
            "ece": round(float(ece), 6),
            "positive_rate": round(float(y.mean()), 6) if y.size else None,
            "mean_prob": round(float(p.mean()), 6) if p.size else None,
            "reliability_bins": bins,
        }
    )
    return out
