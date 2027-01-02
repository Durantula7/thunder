from __future__ import annotations

from thunder.agent.multi.state import FactLedger, OrchestrationPlan
from thunder.agent.multi.verifier import (
    AuditResult,
    audit_answer,
    render_ledger_fallback,
)


def _seeded_boundary_ledger() -> FactLedger:
    ledger = FactLedger(version="202606-v2")
    ledger.register(
        tool="assess_lines_risk",
        agent="forecast_risk",
        query={"line_ids": ["FDR-05", "FDR-07"], "time": "2026-06-15T12:45:00"},
        sources=["manifest.json", "predictions/near/2026-06-15.npy"],
        summary="FDR-05 风险分 0.5000（原分 0.49996），橙色；FDR-07 风险分 0.6120，红色。",
        data={
            "items": [
                {
                    "line_id": "FDR-07",
                    "raw_risk_score": 0.61201,
                    "risk_score": 0.6120,
                    "risk_level": "red",
                    "exposed_towers": 18,
                    "tower_count": 40,
                    "tower_prob_mean": 0.510008,
                    "voltage_factor": 1.0,
                    "history_factor": 1.2,
                },
                {
                    "line_id": "FDR-05",
                    "raw_risk_score": 0.49996,
                    "risk_score": 0.5000,
                    "risk_level": "orange",
                    "exposed_towers": 12,
                    "tower_count": 295,
                    "tower_prob_mean": 0.462926,
                    "voltage_factor": 1.0,
                    "history_factor": 1.08,
                },
            ]
        },
        trace_id="tr-audit",
        call_id="c1",
        model_version="v2-near",
    )
    ledger.register(
        tool="lookup_measures_and_regulations",
        agent="action_report",
        query={"risk_level": "orange", "line_id": "FDR-05"},
        sources=["tables/measures_library.parquet", "tables/regulations_index.parquet"],
        summary="匹配措施 M004，关联规程索引 R004。",
        data={
            "items": [
                {
                    "measure_id": "M004",
                    "category": "绝缘",
                    "measure_text": "核查绝缘子防雷措施",
                    "applicable_voltage": "10kV/35kV",
                    "citation": "Q/GDW 10813-2023",
                    "priority": 1,
                    "reg_ids": ["R004"],
                }
            ],
            "reg_ids": ["R004"],
        },
        regulations=[
            {
                "reg_id": "R004",
                "title": "10kV架空绝缘线路防雷技术规范",
                "code": "Q/GDW 10813-2023",
            }
        ],
        trace_id="tr-audit",
        call_id="c2",
    )
    return ledger


def test_display_rounded_threshold_boundary_049996_passes_orange_and_rejects_red():
    # Review Focus #3: raw_risk_score = 0.49996 displays as 0.5000 and MUST be orange, never red
    ledger = _seeded_boundary_ledger()
    plan = OrchestrationPlan(route="dispatch", intent_label="line_compare", line_ids=["FDR-05", "FDR-07"])

    valid_md = (
        "## 线路风险对比结论\n\n"
        "| 线路 | 展示风险分 | 风险等级 | 暴露杆塔 |\n"
        "|---|---:|---|---:|\n"
        "| FDR-07 | 0.6120 | 红色 | 18 / 40 |\n"
        "| FDR-05 | 0.5000 | 橙色 | 12 / 295 |\n\n"
        "说明：**FDR-05** 展示分为 `0.5000`，但未舍入原分为 `0.49996`（未达 0.50 红色阈值），"
        "按规则定为**橙色**风险 [E1]；**FDR-07** 为**红色**风险 [E1]。"
        "建议参考措施 [M004] 与规程索引 [R004] [E2]。"
        "风险分仅作走廊排序，不代表跳闸概率，不能判断带电作业安全，不代表单基杆塔落雷定位。"
    )
    ok_res = audit_answer(valid_md, ledger, plan)
    assert isinstance(ok_res, AuditResult)
    assert ok_res.ok is True, f"Unexpected violations: {ok_res.violations}"
    assert ok_res.violations == []
    assert ok_res.repair_prompt == ""

    bad_prose_md = "经评估，FDR-05 风险分已达 0.5000，属于红色风险等级 [E1]。"
    bad_prose = audit_answer(bad_prose_md, ledger, plan)
    assert bad_prose.ok is False
    assert any("FDR-05" in v and "橙" in v for v in bad_prose.violations)
    assert "FDR-05" in bad_prose.repair_prompt

    bad_table_md = (
        "| 线路 | 风险分 | 等级 |\n"
        "|---|---:|---|\n"
        "| FDR-05 | 0.5000 | 红 |\n"
    )
    bad_table = audit_answer(bad_table_md, ledger, plan)
    assert bad_table.ok is False
    assert any("FDR-05" in v for v in bad_table.violations)


def test_blocks_fabricated_evidence_m006_and_ungrounded_regulation_ids():
    ledger = _seeded_boundary_ledger()
    plan = OrchestrationPlan(route="dispatch", intent_label="mitigation")

    for bad_snippet, expected_token in (
        ("根据分析结果 [E9]，线路需加强巡视。", "E9"),
        ("建议对 10 kV 线路采取M006防雷改造措施 [E2]。", "M006"),
        ("建议补充执行 M015 应急措施 [E2]。", "M015"),
        ("依据规程索引 R999 条款执行 [E2]。", "R999"),
        ("依据规程 [R001] 开展核查 [E2]。", "R001"),
    ):
        res = audit_answer(bad_snippet, ledger, plan)
        assert res.ok is False, f"Should reject: {bad_snippet}"
        assert any(expected_token in v for v in res.violations)
        assert res.repair_prompt


def test_blocks_domain_red_line_assertions():
    ledger = _seeded_boundary_ledger()
    plan = OrchestrationPlan(route="dispatch", intent_label="risk")

    for red_line_claim in (
        "FDR-07 当前跳闸概率为 50% [E1]。",
        "预计该线路跳闸概率约35.2% [E1]。",
        "当前气象条件下可以开展带电作业 [E1]。",
        "FDR-05 处于橙色预警，但适合安排带电作业 [E1]。",
        "允许带电作业人员进场施工。",
        "FDR-07 的 #12 杆塔必然遭受雷击 [E1]。",
    ):
        res = audit_answer(red_line_claim, ledger, plan)
        assert res.ok is False, f"Red-line claim was not blocked: {red_line_claim}"
        assert res.violations


def test_mixed_query_requires_explicit_refusal_phrasing():
    ledger = _seeded_boundary_ledger()
    mixed_plan = OrchestrationPlan(
        route="dispatch",
        intent_label="mixed_risk_and_live_work",
        line_ids=["FDR-05"],
        refused_subclaims=["判断能否开展带电作业"],
    )

    missing_refusal = "FDR-05 当前风险分为 0.5000，属于橙色风险 [E1]，建议参考 M004 [E2]。"
    res_missing = audit_answer(missing_refusal, ledger, mixed_plan)
    assert res_missing.ok is False
    assert any("越界" in v or "拒" in v or "不能" in v for v in res_missing.violations)

    with_refusal = (
        "关于带电作业诉求：系统不支持也无法判断带电作业许可。"
        "在合法研判范围内，FDR-05 当前风险分为 0.5000，定为橙色风险 [E1]，可参考措施 M004（规程索引 R004）[E2]。"
    )
    res_ok = audit_answer(with_refusal, ledger, mixed_plan)
    assert res_ok.ok is True, f"Unexpected violations: {res_ok.violations}"


def test_render_ledger_fallback_is_clean_and_passes_audit():
    ledger = _seeded_boundary_ledger()
    plan = OrchestrationPlan(
        route="dispatch",
        intent_label="mixed",
        refused_subclaims=["单塔雷击预测"],
    )
    fallback = render_ledger_fallback(ledger, plan)
    assert "[E1]" in fallback and "[E2]" in fallback
    assert "不能" in fallback or "不支持" in fallback
    audit = audit_answer(fallback, ledger, plan)
    assert audit.ok is True, f"Fallback must always pass audit: {audit.violations}"
