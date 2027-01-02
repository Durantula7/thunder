from __future__ import annotations

import json

import pytest

from thunder.agent.multi.state import FactLedger
from thunder.agent.multi.tools_v2 import (
    ALL_V2_TOOLS,
    SPECIALIST_TOOLS,
    DefaultTableKnowledgePort,
    KnowledgePort,
    execute_v2_tool,
    specialist_tool_definitions,
)
from thunder.application.reports import prepare_report, report_key


def test_all_12_tools_execute_share_reference_tools_and_deduplicate_via_ledger(
    q, monkeypatch
):
    assert len(ALL_V2_TOOLS) == 12
    assert SPECIALIST_TOOLS == {
        "supervisor": ("inspect_system_capabilities",),
        "obs_env": (
            "query_lightning_activity",
            "query_corridor_weather",
            "lookup_line_profile",
            "query_line_fault_history",
        ),
        "forecast_risk": (
            "query_grid_forecast",
            "assess_lines_risk",
            "rank_all_lines",
            "query_risk_trajectory",
            "diagnose_forecast_verification",
            "lookup_line_profile",
            "query_line_fault_history",
            "lookup_measures_and_regulations",
        ),
        "action_report": (
            "lookup_measures_and_regulations",
            "lookup_line_profile",
            "query_line_fault_history",
            "compile_warning_report",
        ),
    }
    for role, names in SPECIALIST_TOOLS.items():
        defs = specialist_tool_definitions(role)
        assert [d["function"]["name"] for d in defs] == list(names)

    ledger = FactLedger(version=q.version)
    calls = [
        ("supervisor", "inspect_system_capabilities", {}),
        ("obs_env", "lookup_line_profile", {"line_ids": ["FDR-05", "FDR-07"]}),
        (
            "obs_env",
            "query_lightning_activity",
            {
                "start_time": "2026-06-15T11:45:00",
                "end_time": "2026-06-15T12:45:00",
                "line_id": "FDR-05",
                "polarity": "negative",
            },
        ),
        (
            "obs_env",
            "query_corridor_weather",
            {
                "start_time": "2026-06-15T10:00:00",
                "end_time": "2026-06-15T13:00:00",
                "line_id": "FDR-05",
            },
        ),
        ("obs_env", "query_line_fault_history", {"line_ids": ["FDR-05"]}),
        (
            "forecast_risk",
            "query_grid_forecast",
            {"time": "2026-06-15T12:45:00", "line_id": "FDR-05"},
        ),
        (
            "forecast_risk",
            "assess_lines_risk",
            {"line_ids": ["FDR-05", "FDR-07"], "time": "2026-06-15T12:45:00"},
        ),
        (
            "forecast_risk",
            "rank_all_lines",
            {"time": "2026-06-15T12:45:00", "top_n": 5},
        ),
        (
            "forecast_risk",
            "query_risk_trajectory",
            {
                "line_id": "FDR-05",
                "start_time": "2026-06-15T12:00:00",
                "end_time": "2026-06-15T15:00:00",
                "mode": "frames",
            },
        ),
        (
            "forecast_risk",
            "diagnose_forecast_verification",
            {"time": "2026-06-15T12:45:00"},
        ),
        (
            "action_report",
            "lookup_measures_and_regulations",
            {"risk_level": "red", "line_id": "FDR-05"},
        ),
        (
            "action_report",
            "compile_warning_report",
            {"time": "2026-06-15T12:45:00", "top_n": 5},
        ),
    ]
    for idx, (role, name, args) in enumerate(calls, 1):
        out = execute_v2_tool(
            q,
            ledger,
            agent_name=role,
            iteration=1,
            tool_name=name,
            args=args,
            trace_id="t1",
            call_id=f"c{idx}",
        )
        assert out["result"]["ok"], f"{name} failed: {out}"
        assert out["deduplicated"] is False
        assert out["evidence_id"].startswith("E")
        assert json.loads(json.dumps(out["result"], allow_nan=False)) == out["result"]

    assert len(ledger.entries) == 12

    # Verify duplicate tool call hits FactLedger cache without calling q.call again
    hits = 0
    orig = q.call

    def counted(op, **kw):
        nonlocal hits
        hits += 1
        return orig(op, **kw)

    monkeypatch.setattr(q, "call", counted)
    dup = execute_v2_tool(
        q,
        ledger,
        agent_name="action_report",
        iteration=2,
        tool_name="query_line_fault_history",
        args={"line_ids": ["FDR-05"]},
        trace_id="t1",
        call_id="c-dup",
    )
    assert dup["result"]["ok"] and dup["deduplicated"] is True and hits == 0
    assert dup["evidence_id"] == "E5"
    assert len(ledger.entries) == 12


def test_all_missing_weather_never_zero_fills_or_emits_nan(q, monkeypatch):
    # Review Focus #2: 100% missing elements must return None (null) with missing_ratio == 1.0
    ledger_real = FactLedger(version=q.version)
    real_out = execute_v2_tool(
        q,
        ledger_real,
        agent_name="obs_env",
        iteration=1,
        tool_name="query_corridor_weather",
        args={
            "start_time": "2026-06-15T11:00:00",
            "end_time": "2026-06-15T13:00:00",
            "line_id": "FDR-05",
        },
        trace_id="t-real",
        call_id="cw-real",
    )
    assert real_out["result"]["ok"]
    real_elements = real_out["result"]["data"]["elements"]
    # In synthetic fixture, temp and ws are NULL across all cells while precip/rh/press exist on cell 2160
    assert real_elements["temp"]["mean"] is None
    assert real_elements["temp"]["min"] is None
    assert real_elements["temp"]["max"] is None
    assert real_elements["temp"]["missing_ratio"] == 1.0
    assert real_elements["rh"]["observed_count"] == 1
    assert real_elements["rh"]["mean"] == pytest.approx(80.12)

    orig = q.call

    def all_null_weather(op, **kw):
        if op == "getWeather":
            return {
                "version": q.version,
                "request_id": "r1",
                "total": 1,
                "next_offset": None,
                "items": [
                    {
                        "time": "2026-06-15T12:00:00",
                        "cell_id": kw["cell_id"],
                        "precip": None,
                        "temp": None,
                        "rh": None,
                        "press": None,
                        "ws": None,
                        "missing_fields": ["precip", "temp", "rh", "press", "ws"],
                    }
                ],
            }
        return orig(op, **kw)

    monkeypatch.setattr(q, "call", all_null_weather)
    ledger = FactLedger(version=q.version)
    out = execute_v2_tool(
        q,
        ledger,
        agent_name="obs_env",
        iteration=1,
        tool_name="query_corridor_weather",
        args={
            "start_time": "2026-06-15T11:00:00",
            "end_time": "2026-06-15T13:00:00",
            "line_id": "FDR-05",
        },
        trace_id="t2",
        call_id="cw",
    )
    assert out["result"]["ok"]
    for elem_name in ("precip", "temp", "rh", "press", "ws"):
        elem = out["result"]["data"]["elements"][elem_name]
        assert elem["mean"] is None
        assert elem["min"] is None
        assert elem["max"] is None
        assert elem["observed_count"] == 0
        assert elem["missing_ratio"] == 1.0
    assert json.loads(json.dumps(out["result"], allow_nan=False)) == out["result"]


def test_knowledge_port_excludes_m006_and_supports_custom_port(q, monkeypatch):
    port = DefaultTableKnowledgePort()
    assert isinstance(port, KnowledgePort)

    # Even if findMeasures returned M006, DefaultTableKnowledgePort hard-excludes M006 for 10 kV
    orig = q.call

    def inject_m006(op, **kw):
        res = orig(op, **kw)
        if op == "findMeasures":
            res = {
                **res,
                "items": [
                    *res["items"],
                    {
                        "measure_id": "M006",
                        "category": "防雷装置",
                        "measure_text": "35kV 避雷线措施",
                        "applicable_voltage": "35kV及以上",
                        "source_type": "历史经验",
                        "citation": "测试来源",
                        "priority": 1,
                        "reg_ids": [],
                    },
                ],
            }
        return res

    monkeypatch.setattr(q, "call", inject_m006)
    ledger = FactLedger(version=q.version)
    out = execute_v2_tool(
        q,
        ledger,
        agent_name="forecast_risk",
        iteration=1,
        tool_name="lookup_measures_and_regulations",
        args={"risk_level": "orange", "reg_id": "R004", "top_k": 5},
        trace_id="tk",
        call_id="ck1",
    )
    assert out["result"]["ok"]
    mids = {m["measure_id"] for m in out["result"]["data"]["items"]}
    assert "M006" not in mids
    assert "M006" not in ledger.allowed_measures
    assert "R004" in out["result"]["data"]["reg_ids"]
    assert "R004" in ledger.allowed_regs

    class StubKnowledgePort:
        def search(
            self,
            queries,
            *,
            query=None,
            risk_level=None,
            line_id=None,
            reg_id=None,
            top_k=5,
        ):
            return {
                "items": [
                    {
                        "measure_id": "M001",
                        "category": "防雷装置",
                        "measure_text": "安装防雷器",
                        "applicable_voltage": "10kV/35kV",
                        "source_type": "规程",
                        "citation": "Q/GDW 10813-2023",
                        "priority": 1,
                        "reg_ids": ["R004"],
                    }
                ],
                "reg_ids": ["R004"],
                "regulations": [
                    {
                        "reg_id": "R004",
                        "title": "10kV架空绝缘线路防雷技术规范",
                        "code": "Q/GDW 10813-2023",
                        "issuer": "测试",
                        "year": 2023,
                        "relevant_content": "防雷",
                        "citation": "索引",
                    }
                ],
            }

    ledger_custom = FactLedger(version=q.version)
    custom_out = execute_v2_tool(
        q,
        ledger_custom,
        agent_name="action_report",
        iteration=1,
        tool_name="lookup_measures_and_regulations",
        args={"query": "防雷器"},
        trace_id="tk2",
        call_id="ck2",
        knowledge_port=StubKnowledgePort(),
    )
    assert custom_out["result"]["ok"]
    assert custom_out["result"]["data"]["items"][0]["measure_id"] == "M001"
    assert "M001" in ledger_custom.allowed_measures
    assert "R004" in ledger_custom.allowed_regs


def test_assess_lines_risk_batch_comparison_and_trajectory_leads_summary(q):
    ledger = FactLedger(version=q.version)
    batch = execute_v2_tool(
        q,
        ledger,
        agent_name="forecast_risk",
        iteration=1,
        tool_name="assess_lines_risk",
        args={
            "line_ids": ["FDR-01", "FDR-05", "FDR-09"],
            "time": "2026-06-15T12:45:00",
        },
        trace_id="tb",
        call_id="cb1",
    )
    assert batch["result"]["ok"]
    items = batch["result"]["data"]["items"]
    assert len(items) == 3
    required_keys = {
        "line_id",
        "raw_risk_score",
        "risk_score",
        "risk_level",
        "exposed_towers",
        "tower_count",
        "tower_prob_mean",
        "voltage_factor",
        "history_factor",
        "contributions",
    }
    for item in items:
        assert required_keys <= item.keys()
        assert ledger.line_levels[item["line_id"]] == item["risk_level"]
    # Ordered descending by unrounded raw_risk_score
    assert [x["raw_risk_score"] for x in items] == sorted(
        (x["raw_risk_score"] for x in items), reverse=True
    )

    # Test query_risk_trajectory mode="leads" on h1x24 summarizes peak window without 24-row dump
    leads_out = execute_v2_tool(
        q,
        ledger,
        agent_name="forecast_risk",
        iteration=2,
        tool_name="query_risk_trajectory",
        args={
            "line_id": "FDR-05",
            "start_time": "2026-06-15T12:45:00",
            "product": "h1x24",
            "mode": "leads",
        },
        trace_id="tb",
        call_id="cb2",
    )
    assert leads_out["result"]["ok"]
    ldata = leads_out["result"]["data"]
    assert ldata["mode"] == "leads"
    assert ldata["head_count"] == 24
    assert ldata["peak_by_prob_max"]["valid_start"]
    assert len(ldata["prob_max_range"]) == 2
    assert ldata["hourly_table_omitted"] is True
    assert len(ldata["top_windows"]) <= 3


def test_compile_warning_report_parity_with_prepare_report(q):
    ledger = FactLedger(version=q.version)
    params = {"time": "2026-06-15T12:45:00", "product": "near", "head": 1, "top_n": 5}
    direct_draft, _ = prepare_report(q, params, "tr-direct", "call-direct")

    out = execute_v2_tool(
        q,
        ledger,
        agent_name="action_report",
        iteration=1,
        tool_name="compile_warning_report",
        args={"time": "2026-06-15T12:52:00", "top_n": 5},
        trace_id="tr-direct",
        call_id="call-direct",
    )
    assert out["result"]["ok"]
    assert ledger.draft_report is not None
    assert ledger.draft_report["markdown"] == direct_draft["markdown"]
    assert report_key(ledger.draft_report) == report_key(direct_draft)
    assert [e["id"] for e in ledger.draft_report["evidence"]] == [
        "E1",
        "E2",
        "E3",
        "E4",
        "E5",
    ]
    assert len(ledger.line_levels) == 10


@pytest.mark.parametrize(
    ("role", "tool", "args"),
    [
        ("obs_env", "nonexistent_tool", {}),
        ("obs_env", "compile_warning_report", {"time": "2026-06-15T12:45:00"}),
        ("action_report", "query_corridor_weather", {"start_time": "2026-06-15T11:00:00", "end_time": "2026-06-15T12:00:00", "line_id": "FDR-05"}),
        ("obs_env", "lookup_line_profile", {"line_ids": ["FDR-99"]}),
        ("obs_env", "lookup_line_profile", {"extra_param": 1}),
        ("obs_env", "query_corridor_weather", {"start_time": "2026-06-15T11:00:00", "end_time": "2026-06-15T12:00:00"}),
        ("obs_env", "query_lightning_activity", {"start_time": "2026-07-02T00:00:00"}),
        ("forecast_risk", "query_grid_forecast", {"time": "2026-06-15T12:45:00", "cell_id": 9999}),
        ("forecast_risk", "query_grid_forecast", {"time": "2026-06-15T12:45:00", "top_n": True}),
        ("forecast_risk", "assess_lines_risk", {"line_ids": [], "time": "2026-06-15T12:45:00"}),
        ("forecast_risk", "query_risk_trajectory", {"start_time": "2026-06-15T12:00:00", "mode": "frames"}),
    ],
)
def test_invalid_inputs_and_unauthorized_calls_return_structured_chinese_errors(
    q, role, tool, args
):
    ledger = FactLedger(version=q.version)
    out = execute_v2_tool(
        q,
        ledger,
        agent_name=role,
        iteration=1,
        tool_name=tool,
        args=args,
        trace_id="te",
        call_id="ce",
    )
    assert out["result"]["ok"] is False
    assert set(out["result"]) == {"ok", "tool", "error"}
    assert "Traceback" not in out["result"]["error"]
    assert len(ledger.entries) == 0


def test_unexpected_runtime_exception_never_leaks_traceback(q, monkeypatch):
    def boom(*_a, **_kw):
        raise RuntimeError("secret-internal-failure-detail")

    monkeypatch.setattr(q, "call", boom)
    ledger = FactLedger(version=q.version)
    out = execute_v2_tool(
        q,
        ledger,
        agent_name="obs_env",
        iteration=1,
        tool_name="lookup_line_profile",
        args={"line_ids": ["FDR-05"]},
        trace_id="tb",
        call_id="cb",
    )
    assert out["result"]["ok"] is False
    assert "secret-internal" not in json.dumps(out, ensure_ascii=False)
    assert "Traceback" not in json.dumps(out, ensure_ascii=False)
