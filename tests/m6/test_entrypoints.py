"""Explicit probe authorization and isolated CLI/evaluation entry points."""

from __future__ import annotations

import asyncio
import importlib
import json

from langchain_core.messages import AIMessage, ToolMessage

from scripts import lightning_agent
from thunder.agent.planners import LLMPlanner, preflight


class ProbeEndpoint:
    def __init__(self, responses):
        self.outputs = iter(responses)
        self.calls = []

    def bind_tools(self, tools):
        assert [spec["function"]["name"] for spec in tools] == ["query_lightning"]
        return self

    async def ainvoke(self, messages):
        self.calls.append(list(messages))
        return next(self.outputs)


def test_probe_requests_two_calls_and_supplies_only_synthetic_errors():
    first = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "query_lightning",
                "id": str(i),
                "args": {"start_time": f"2000-01-01T0{i}:00:00"},
            }
            for i in (1, 2)
        ],
    )
    stub = ProbeEndpoint([first, AIMessage(content="模拟查询失败")])
    assert asyncio.run(preflight(LLMPlanner(stub))) == {"ok": True, "model_calls": 2}
    history = stub.calls[-1]
    assert all(
        "FDR" not in str(m.content) and "2026" not in str(m.content) for m in history
    )
    assert [m.tool_call_id for m in history if isinstance(m, ToolMessage)] == ["1", "2"]
    rejected = ProbeEndpoint([AIMessage(content="直接答复")])
    assert not asyncio.run(preflight(LLMPlanner(rejected)))["ok"]


def test_command_line_and_eval_never_use_production_database(
    q, monkeypatch, tmp_path, capsys
):
    original = tmp_path / "must-not-exist.sqlite3"
    monkeypatch.setenv("AGENT_DB_PATH", str(original))
    monkeypatch.setenv("THUNDER_RESULTS_DIR", str(tmp_path))
    assert (
        lightning_agent.main(
            ["--message", "FDR-05 风险如何？", "--message", "6月15日 12:45"]
        )
        == 0
    )
    output = capsys.readouterr().out
    assert "need_input" in output and "answered" in output
    assert not original.exists()
    previous = tmp_path / "risk_report.md"
    previous.write_text("previous", encoding="utf8")
    evaluate = importlib.import_module("scripts.06_eval_m6_agent").evaluate
    assert evaluate("rule", "release") == 2
    assert evaluate("rule", "smoke") == 0
    assert not original.exists() and previous.read_text(encoding="utf8") == "previous"
    outputs = [
        json.loads(x.read_text(encoding="utf8"))
        for x in (tmp_path / "runtime" / "eval").glob("*/agent_trace.json")
    ]
    smoke = next(x for x in outputs if x["suite"] == "smoke")
    assert smoke["source"] == "fixture"
    assert all(x["status"] == "通过" for x in smoke["cases"])
    assert "session_id" not in json.dumps(smoke)
