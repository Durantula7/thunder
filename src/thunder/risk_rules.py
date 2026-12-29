"""官方线路风险聚合与二分类检验纯函数（零外部依赖，供 A/C 自愿复用以消除口径漂移）。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from thunder.config import (
    DEFAULT_EXPOSE_THRESHOLD,
    DEFAULT_HIST_SLOPE,
    HIST_FAULT_CAP,
    RISK_LEVEL_THRESHOLDS,
)
from thunder.exceptions import ValidationInputError

RiskLevel = Literal["红", "橙", "黄", "蓝"]


def classify_risk_level(risk_score: float) -> RiskLevel:
    """按任务书官方阈值划分线路风险等级：>=0.50 红、>=0.35 橙、>=0.20 黄、其余蓝。"""
    if risk_score >= RISK_LEVEL_THRESHOLDS["红"]:
        return "红"
    if risk_score >= RISK_LEVEL_THRESHOLDS["橙"]:
        return "橙"
    if risk_score >= RISK_LEVEL_THRESHOLDS["黄"]:
        return "黄"
    return "蓝"


def compute_line_risk_metrics(
    tower_probs: Sequence[float],
    *,
    voltage_kv: float = 10.0,
    historical_fault_count: int = 0,
    expose_threshold: float = DEFAULT_EXPOSE_THRESHOLD,
    use_hist_coeff: bool = True,
    hist_slope: float = DEFAULT_HIST_SLOPE,
    use_voltage_coeff: bool = True,
    severity_multiplier: float = 1.0,
    top_k: int | None = None,
) -> dict[str, float | int | RiskLevel]:
    """按任务书公式计算单条线路的风险分、风险等级与暴露杆塔数。

    公式：
        risk_score = base_prob * voltage_coeff * hist_coeff
        voltage_coeff = (voltage_kv / 10.0 if use_voltage_coeff else 1.0) * severity_multiplier
        hist_coeff = 1.0 + min(historical_fault_count, 5) * hist_slope  (启用时)
    """
    if not tower_probs:
        raise ValidationInputError("杆塔概率序列不能为空，无法计算线路风险。")
    if severity_multiplier <= 0:
        raise ValidationInputError("严重度系数 severity_multiplier 必须大于 0。")
    if top_k is not None and top_k <= 0:
        raise ValidationInputError("top_k 必须为正整数。")

    probs = [float(p) for p in tower_probs]
    if top_k is not None:
        selected = sorted(probs, reverse=True)[: min(top_k, len(probs))]
    else:
        selected = probs

    base_prob = sum(selected) / len(selected)
    voltage_coeff = ((voltage_kv / 10.0) if use_voltage_coeff else 1.0) * severity_multiplier
    hist_coeff = (1.0 + min(max(historical_fault_count, 0), HIST_FAULT_CAP) * hist_slope) if use_hist_coeff else 1.0

    risk_score = round(base_prob * voltage_coeff * hist_coeff, 4)
    exposed_towers = sum(1 for p in probs if p >= expose_threshold)

    return {
        "tower_prob_mean": round(sum(probs) / len(probs), 4),
        "base_prob": round(base_prob, 4),
        "voltage_coeff": round(voltage_coeff, 4),
        "hist_coeff": round(hist_coeff, 4),
        "risk_score": risk_score,
        "risk_level": classify_risk_level(risk_score),
        "exposed_towers": exposed_towers,
        "tower_count": len(probs),
    }


def compute_binary_metrics(tp: int, fp: int, fn: int, tn: int) -> dict[str, float | int]:
    """根据混淆矩阵手算 POD、FAR、CSI 与 HSS（除数为 0 时安全返回 0.0）。"""
    if min(tp, fp, fn, tn) < 0:
        raise ValidationInputError("混淆矩阵计数不能为负数。")

    pod = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    far = fp / (tp + fp) if (tp + fp) > 0 else 0.0
    csi = tp / (tp + fn + fp) if (tp + fn + fp) > 0 else 0.0

    hss_num = 2.0 * (tp * tn - fn * fp)
    hss_den = (tp + fn) * (fn + tn) + (tp + fp) * (fp + tn)
    hss = hss_num / hss_den if hss_den > 0 else 0.0

    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "pod": round(pod, 6),
        "far": round(far, 6),
        "csi": round(csi, 6),
        "hss": round(hss, 6),
    }
