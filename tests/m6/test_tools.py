from __future__ import annotations

import asyncio
import json
import time

import pytest

from scripts.agent_tools import CORE_TOOLS, build_report, query_lightning
from thunder.agent.tools import call_tool
from thunder.application.reports import report_key
from thunder.exceptions import DataNotReadyError

BASE = {"time": "2026-06-15T12:45:00", "product": "near", "head": 1}
REPORT = {**BASE, "top_n": 5}


def test_public_tool_contracts(q):
    inputs = {
        "get_data_capabilities": {},
        "query_lightning": {"start_time": "2026-06-15T11:45:00"},
        "query_grid_probability": {**BASE, "cell_id": 0},
        "assess_line_risk": {**BASE, "line_id": "FDR-05"},
        "rank_risk_lines": BASE,
        "search_measures": {"line_id": "FDR-01"},
        "build_report": REPORT,
    }
    assert inputs.keys() == CORE_TOOLS.keys()
    for name, params in inputs.items():
        result = CORE_TOOLS[name](q, **params)
        assert result["ok"] and result["tool"] == name
        assert set(result) == {
            "ok",
            "tool",
            "query",
            "data",
            "sources",
            "caveats",
            "summary",
        }
        assert all(result[k] for k in ("sources", "caveats", "summary"))
        assert json.loads(json.dumps(result, allow_nan=False)) == result


@pytest.mark.parametrize(
    ("tool", "params"),
    [
        (
            "query_lightning",
            {"start_time": "2026-06-01T00:00:00", "end_time": "2026-06-02T00:01:00"},
        ),
        ("query_lightning", {"start_time": "2026-07-01T00:00:00"}),
        ("query_grid_probability", {**BASE, "cell_id": -1}),
        ("query_grid_probability", {**BASE, "cell_id": 4615}),
        ("query_grid_probability", {**BASE, "top_n": 101}),
        ("query_grid_probability", {**BASE, "top_n": True}),
        ("assess_line_risk", {**BASE, "line_id": "FDR-99"}),
        ("assess_line_risk", {**BASE, "line_id": "FDR-01", "head": -1}),
        ("assess_line_risk", {**BASE, "line_id": "FDR-01", "head": 2}),
        ("search_measures", {"top_k": 19}),
        ("rank_risk_lines", {**BASE, "top_n": 11}),
        ("build_report", {**BASE, "session_id": "other"}),
        ("nonexistent", {}),
    ],
)
def test_invalid_input_is_structured(q, tool, params):
    result = call_tool(q, tool, **params)
    assert set(result) == {"ok", "tool", "error"} and not result["ok"]
    assert "Traceback" not in result["error"]


def test_millisecond_range_and_empty(q):
    data = query_lightning(q, "2026-06-15T12:44:59.999", "2026-06-15T12:45:00")["data"]
    assert data["total_strokes"] == 1
    zero = query_lightning(q, "2026-06-30T23:00:00")
    assert zero["query"]["end_time"] == "2026-07-01T00:00:00"
    assert zero["data"]["total_strokes"] == 0 and zero["data"]["max_current_ka"] is None


def test_chat_button_same_body_and_snapshot_reuse(ask, q, agent, monkeypatch):
    out = ask("生成 6月15日12:52 起预警报告")
    report = out["draft"]
    direct = asyncio.run(agent.report(q, REPORT, "trace-direct", time.monotonic() + 10))
    assert direct["model_calls"] == direct["iterations"] == 0
    assert report["markdown"] == direct["draft"]["markdown"]
    assert report_key(report) == report_key(direct["draft"])
    assert report["markdown"].count("\n## ") == 5
    assert [e["id"] for e in report["evidence"]] == [f"E{i}" for i in range(1, 6)]
    assert "12:45:00" in report["markdown"] and "12:52:00" not in report["markdown"]
    assert len(out["calls"][1]["facts"]["E4"]["data"]["rank"]) == 10
    monkeypatch.setattr(
        q,
        "report_for_key",
        lambda key: report if key == report_key(report) else None,
        raising=False,
    )
    original = q.call
    allowed = {"getCapabilities", "getAvailability", "getMeta"}

    def read_without_new_data(op, **args):
        assert op in allowed
        return original(op, **args)

    monkeypatch.setattr(q, "call", read_without_new_data)
    again = ask("生成6月15日12:45预警报告")
    assert again["draft"]["report_id"] == report["report_id"]
    assert again["calls"][-1]["facts"]["reused_trace_id"] == report["trace_id"]


def test_missing_labels_allowed_missing_observations_block(ask, q, monkeypatch):
    original = q.call

    def no_labels(op, **args):
        row = original(op, **args)
        if op == "getForecast":
            row["verification"] = None
        return row

    monkeypatch.setattr(q, "call", no_labels)
    assert "暂不可校验" in ask("生成6月15日12:45预警报告")["draft"]["markdown"]

    def no_obs(op, **args):
        if op == "getObservations":
            raise DataNotReadyError("实况缺失。")
        return original(op, **args)

    monkeypatch.setattr(q, "call", no_obs)
    failed = ask("生成6月15日12:45预警报告")
    assert failed["chat"]["status"] == "tool_error" and failed["draft"] is None


def test_month_start_with_issued_forecast_cannot_publish_without_e2(q, monkeypatch):
    original = q.call

    def publish_first(op, **args):
        if op == "getAvailability":
            return {
                "version": q.version,
                "products": [
                    {
                        "product": "near",
                        "date": "2026-06-01",
                        "frame_ids": [0, 1, 2, 3],
                        "model_version": "fixture-near",
                    }
                ],
            }
        return original(op, **args)

    monkeypatch.setattr(q, "call", publish_first)
    for minute in ("00", "15", "30", "45"):
        result = build_report(q, "2026-06-01T00:" + minute + ":00")
        assert not result["ok"] and "前一小时" in result["error"]


def test_different_line_is_rejected_before_rendering(ask, q, monkeypatch):
    original = q.call

    def wrong_line(op, **args):
        if op == "getLineDetail":
            args["line_id"] = "FDR-03"
        return original(op, **args)

    monkeypatch.setattr(q, "call", wrong_line)
    out = ask("6月15日12:45 FDR-05 风险如何")
    assert out["chat"]["status"] == "tool_error"
    assert "FDR-03" not in out["chat"]["answer"]


def test_tool_exception_never_exposes_traceback(ask, q, monkeypatch):
    def crash(*args, **kwargs):
        raise RuntimeError("internal-only-placeholder")

    monkeypatch.setattr(q, "call", crash)
    out = ask("查询防雷措施")
    assert out["chat"]["status"] == "tool_error"
    assert "internal-only" not in json.dumps(out)
    denied = ask("未来24小时逐小时预报")
    assert denied["chat"]["status"] == "refused"
