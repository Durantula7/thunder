"""公共核心底座（网格/时间换算与官方风险规则）单元测试。"""

from __future__ import annotations

import pytest

from thunder.exceptions import ValidationInputError
from thunder.grid_utils import (
    cell_id_from_rc,
    day_to_frame_range,
    frame_idx_to_time,
    rc_from_cell_id,
    time_to_frame_idx,
    validate_prediction_frame_idx,
    validate_product_head,
)
from thunder.risk_rules import (
    classify_risk_level,
    compute_binary_metrics,
    compute_line_risk_metrics,
)


def test_cell_id_roundtrip_and_bounds() -> None:
    assert cell_id_from_rc(0, 0) == 0
    assert cell_id_from_rc(64, 70) == 4614
    assert rc_from_cell_id(cell_id_from_rc(12, 34)) == (12, 34)

    with pytest.raises(ValidationInputError):
        cell_id_from_rc(65, 0)
    with pytest.raises(ValidationInputError):
        rc_from_cell_id(4615)


def test_time_to_frame_floor_alignment_and_bounds() -> None:
    # 向下对齐至不晚于它的 15 min 帧
    idx, aligned = time_to_frame_idx("2026-06-15 12:47:30")
    assert aligned == "2026-06-15 12:45:00"
    assert idx == 14 * 96 + 51
    assert frame_idx_to_time(idx) == "2026-06-15 12:45:00"

    # 月末最后一帧 [23:45:00, 次日 00:00:00) 正常映射至 2879
    last_idx, last_aligned = time_to_frame_idx("2026-06-30 23:59:47.706")
    assert last_idx == 2879
    assert last_aligned == "2026-06-30 23:45:00"

    with pytest.raises(ValidationInputError):
        time_to_frame_idx("2026-05-31 23:59:00")
    with pytest.raises(ValidationInputError):
        time_to_frame_idx("2026-07-01 00:00:00")
    with pytest.raises(ValidationInputError):
        validate_prediction_frame_idx(2784)


def test_day_range_and_product_head_validation() -> None:
    assert day_to_frame_range("2026-06-15") == (14 * 96, 15 * 96)
    assert validate_product_head("1h_3h", 1) == "0_3h"
    assert validate_product_head("1h_x_24", 23) == "h24"
    assert validate_product_head("3h_x_8", 0) == "s01_00_03h"

    with pytest.raises(ValidationInputError):
        validate_product_head("unknown_prod", 0)
    with pytest.raises(ValidationInputError):
        validate_product_head("1h_3h", 2)


def test_line_risk_formula_and_thresholds() -> None:
    assert classify_risk_level(0.50) == "红"
    assert classify_risk_level(0.35) == "橙"
    assert classify_risk_level(0.20) == "黄"
    assert classify_risk_level(0.1999) == "蓝"

    # mean=0.5, voltage_kv=10 -> 1.0, faults=2 -> 1 + 2*0.04 = 1.08 => score=0.54 (红)
    res = compute_line_risk_metrics([0.4, 0.6], voltage_kv=10.0, historical_fault_count=2)
    assert res["risk_score"] == 0.54
    assert res["risk_level"] == "红"
    assert res["exposed_towers"] == 2

    # 历史故障系数封顶 5 次：1 + 5*0.04 = 1.20
    capped = compute_line_risk_metrics([0.5], voltage_kv=10.0, historical_fault_count=99)
    assert capped["hist_coeff"] == 1.2
    assert capped["risk_score"] == 0.6

    # 严重度乘子敏感性参数生效
    scaled = compute_line_risk_metrics([0.3], voltage_kv=10.0, historical_fault_count=0, severity_multiplier=1.2)
    assert scaled["risk_score"] == 0.36
    assert scaled["risk_level"] == "橙"


def test_confusion_binary_metrics() -> None:
    m = compute_binary_metrics(tp=60, fp=40, fn=20, tn=880)
    assert m["pod"] == round(60 / 80, 6)
    assert m["far"] == round(40 / 100, 6)
    assert m["csi"] == round(60 / 120, 6)
    assert m["hss"] > 0.0

    # 全零场景安全不抛 ZeroDivisionError
    zeros = compute_binary_metrics(tp=0, fp=0, fn=0, tn=100)
    assert zeros["csi"] == 0.0
    assert zeros["hss"] == 0.0
