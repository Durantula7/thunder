"""Exercise the compiled graph and native tool protocol without network access."""

import asyncio
import json
import time
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from thunder.agent.graph import LightningAgent
from thunder.agent.planners import LLMPlanner, RulePlanner, final_message

QUESTION = "6月15日12:45 的 FDR-05 风险如何？"


class PostponeReport(RulePlanner):
    def __init__(self, count):
        self.count = count

    async def decide(self, **kw):
        if self.count:
            self.count -= 1
            return final_message([])
        return await super().decide(**kw)


@pytest.mark.parametrize(
    ("skipped", "status", "has_draft"),
    [(3, "answered", True), (4, "max_iterations", False)],
)
def test_fifth_vs_sixth_report_turn(ask, skipped, status, has_draft):
    engine = LightningAgent(PostponeReport(skipped))
    r = ask("生成 6月15日 12:45 雷电风险预警报告", engine=engine)
    assert r["chat"]["iterations"] == 6
    assert r["chat"]["status"] == status
    assert [s["iteration"] for s in r["steps"]] == [1, skipped + 2]
    assert bool(r["draft"]) == has_draft and bool(r["chat"]["report_id"]) == has_draft
    if not has_draft:
        assert "report_id" not in json.dumps(r["calls"])
        assert not r["chat"]["selection"]


class FakeLLM:
    def __init__(self, reply):
        self.reply = reply
        self.turns = []
        self.names = []

    def bind_tools(self, tools):
        self.names.extend(x["function"]["name"] for x in tools)
        return self

    async def ainvoke(self, messages):
        self.turns.append(messages)
        return self.reply(messages)


def tool(name, params, call_id="id-1"):
    return {"name": name, "args": params, "id": call_id}


@pytest.mark.parametrize(
    "calls",
    [
        [tool("build_report", {"time": "2026-06-15T12:45:00"})],
        [tool("arbitrary_tool", {"dangerous": "never-dispatched"})],
        [
            tool(
                "assess_line_risk", {"time": "2026-06-15T12:45:00", "line_id": "FDR-01"}
            )
        ],
        [
            tool(
                "assess_line_risk",
                {"time": "2026-06-15T12:45:00", "line_id": "FDR-05", "head": 0},
            )
        ],
        [
            tool(
                "assess_line_risk",
                {
                    "time": "2026-06-15T12:45:00",
                    "line_id": "FDR-05",
                    "session_id": "other",
                },
            )
        ],
        [tool("assess_line_risk", {}), tool("build_report", {}, "id-2")],
    ],
)
def test_tool_authority_enforced_before_query(ask, calls):
    llm = FakeLLM(lambda _: AIMessage(content="", tool_calls=calls))
    out = ask(QUESTION, engine=LightningAgent(LLMPlanner(llm)))
    assert out["chat"]["status"] == "tool_error"
    assert out["calls"][0]["denied"] and not out["steps"] and not out["draft"]
    assert out["model_calls"] == 1 and llm.names == ["assess_line_risk"]


def test_native_pairing_language_recovery_and_one_model_per_turn(ask):
    def reply(messages):
        params = json.loads(messages[-1].content)
        if params["tools"]:
            return AIMessage(
                content="",
                tool_calls=[
                    tool(params["tools"], args, f"id-{i}")
                    for i, args in enumerate(params["conditions"])
                ],
            )
        return AIMessage(
            content='{"action":"finish","refs":["T2","T1"],"answer":"共 999999 次"}'
        )

    llm = FakeLLM(reply)
    out = ask(
        "6 月 15 日 11:45 至 12:45 全域与 FDR-05 走廊实况",
        engine=LightningAgent(LLMPlanner(llm)),
    )
    assert out["chat"]["status"] == "answered" and out["chat"]["planner"] == "llm"
    assert out["model_calls"] == out["chat"]["iterations"] == len(llm.turns) == 2
    replies = [m for m in llm.turns[1] if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in replies] == ["id-0", "id-1"]
    assert all(len(m.content) <= 1200 for m in replies)
    assert "999999" not in out["chat"]["answer"] and out["calls"][-1]["render_fallback"]


def test_refuse_duplicate_tool_ids_across_batch(ask):
    def reply(messages):
        p = json.loads(messages[-1].content)
        return AIMessage(
            content="", tool_calls=[tool(p["tools"], args) for args in p["conditions"]]
        )

    out = ask(
        "6 月 15 日 11:45 至 12:45 全域与 FDR-05 走廊实况",
        engine=LightningAgent(LLMPlanner(FakeLLM(reply))),
    )
    assert out["chat"]["status"] == "tool_error" and not out["steps"]


def test_forced_steps_do_not_call_llm_twice(ask):
    llm = FakeLLM(lambda _: final_message(["T1", "T2", "T3"]))
    engine = LightningAgent(LLMPlanner(llm))
    result = ask("结合前一小时实况，研判FDR-05在6月15日12:52的风险", engine=engine)
    assert result["chat"]["iterations"] == 4 and result["model_calls"] == 1
    assert len([m for m in llm.turns[0] if isinstance(m, ToolMessage)]) == 3
    denied = ask("能否带电作业？", engine=engine)
    assert denied["model_calls"] == 0 and denied["chat"]["status"] == "refused"


def test_model_timeout_cannot_silently_fall_back(ask):
    class Slow(RulePlanner):
        mode = "llm"

        async def decide(self, **kwargs):
            await asyncio.sleep(1)

    out = ask(QUESTION, engine=LightningAgent(Slow()), deadline=3.1)
    assert out["chat"]["status"] == "tool_error" and "超时" in out["chat"]["answer"]
    assert not out["draft"] and out["chat"]["selection"] is None


def test_concurrent_graph_runs_do_not_mix_users(agent, q):
    async def run():
        return await asyncio.gather(
            *[
                agent.chat(
                    q,
                    f"6月15日12:45 FDR-0{i} 风险",
                    None,
                    {},
                    uuid4().hex,
                    time.monotonic() + 10,
                )
                for i in (1, 2, 3, 4)
            ]
        )

    outputs = asyncio.run(run())
    assert [r["chat"]["selection"]["line_id"] for r in outputs] == [
        f"FDR-0{i}" for i in (1, 2, 3, 4)
    ]
    assert len({r["calls"][0]["call_id"] for r in outputs}) == 4
