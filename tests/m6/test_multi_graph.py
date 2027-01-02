"""TDD unit and integration tests for M6 Causal-DAG Multi-Agent Orchestration & Audit Loop."""

from __future__ import annotations

import asyncio
import json
import time
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage

from thunder.agent.graph import LightningAgent
from thunder.agent.multi import MultiAgentEngine
from thunder.agent.multi.specialists import ALLOWED_PEER_EDGES


class ScriptedMultiLLM:
    """Offline deterministic LLM stub supporting bind_tools and async invocation."""

    def __init__(self, handler):
        self.handler = handler
        self.bound_tool_names: list[str] = []

    def bind_tools(self, tools):
        clone = ScriptedMultiLLM(self.handler)
        clone.bound_tool_names = [
            t["function"]["name"] if isinstance(t, dict) else t.name for t in tools
        ]
        return clone

    async def ainvoke(self, messages):
        res = self.handler(messages, self.bound_tool_names)
        if asyncio.iscoroutine(res):
            return await res
        return res


def test_minimal_single_specialist_dispatch_and_causal_dag_peer_consultation(q):
    # Review Focus #4: fenced JSON + valid DAG edge (action_report -> forecast_risk) + depth=1 strips consult_peer_specialist & compile_warning_report
    assert ALLOWED_PEER_EDGES == {
        "action_report": frozenset({"forecast_risk", "obs_env"}),
        "forecast_risk": frozenset({"obs_env"}),
        "obs_env": frozenset(),
    }
    invoked_roles: list[str] = []
    depth1_tools: list[list[str]] = []
    emitted_events: list[dict] = []

    def handler(messages, tools):
        sys_text = messages[0].content
        if "[ROLE:ORCHESTRATOR]" in sys_text:
            return AIMessage(
                content="""```json
                {
                  "route": "dispatch",
                  "intent_label": "targeted_mitigation",
                  "time_anchor": "2026-06-15T12:45:00",
                  "product": "near",
                  "head": 1,
                  "line_ids": ["FDR-05"],
                  "tasks": [
                    {
                      "specialist": "action_report",
                      "rationale": "用户询问FDR-05当前应对措施，由处置专家结合风险定级给出措施",
                      "goal": "确认FDR-05当前风险等级并匹配10kV防雷措施"
                    }
                  ]
                }
                ```"""
            )
        if "[ROLE:SPECIALIST:action_report]" in sys_text:
            invoked_roles.append("action_report")
            tool_count = sum(1 for m in messages if m.type == "tool")
            if tool_count == 0:
                assert "consult_peer_specialist" in tools
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "peer-1",
                            "name": "consult_peer_specialist",
                            "args": {
                                "target_specialist": "forecast_risk",
                                "rationale": "共享账本尚无FDR-05在12:45的风险等级，需先定级再选措施",
                                "question": "评估FDR-05在2026-06-15T12:45:00的风险等级",
                                "line_ids": ["FDR-05"],
                                "time": "2026-06-15T12:45:00",
                            },
                        }
                    ],
                )
            if tool_count == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "m-1",
                            "name": "lookup_measures_and_regulations",
                            "args": {"line_id": "FDR-05", "top_k": 3},
                        }
                    ],
                )
            return AIMessage(content="已完成定级协查与措施匹配。")
        if "[ROLE:SPECIALIST:forecast_risk]" in sys_text:
            invoked_roles.append("forecast_risk")
            depth1_tools.append(list(tools))
            if not any(m.type == "tool" for m in messages):
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "r-1",
                            "name": "assess_lines_risk",
                            "args": {"line_ids": ["FDR-05"], "time": "2026-06-15T12:45:00"},
                        }
                    ],
                )
            return AIMessage(content="已返回FDR-05风险定级。")
        if "[ROLE:SYNTHESIZER]" in sys_text:
            return AIMessage(
                content=json.dumps(
                    {
                        "answer": "经协查评估，**FDR-05** 当前走廊风险评估见 [E1]，配套 10 kV 防雷措施见 [E2]。",
                        "memory_ops": [
                            {
                                "kind": "watchlist",
                                "topic_key": "watchlist:primary",
                                "content": "关注 FDR-05",
                                "line_ids": ["FDR-05"],
                                "importance": 4,
                            },
                            {
                                "kind": "domain_note",
                                "topic_key": "score:transient",
                                "content": "FDR-05 风险分 0.5000，落雷 13 次",
                                "line_ids": ["FDR-05"],
                                "importance": 3,
                            },
                        ],
                        "suggestions": [
                            {
                                "label": "查看历史故障",
                                "message": "FDR-05历史上出过哪些雷击故障？",
                                "attach_context": False,
                            }
                        ],
                    },
                    ensure_ascii=False,
                )
            )
        raise AssertionError(f"Unexpected role prompt: {sys_text[:120]}")

    engine = MultiAgentEngine(model=ScriptedMultiLLM(handler))
    out = asyncio.run(
        engine.chat(
            q,
            "记住我关注FDR-05，看看它6月15日12:45该采取什么防雷措施",
            None,
            {},
            uuid4().hex,
            time.monotonic() + 15,
            emit=emitted_events.append,
        )
    )
    assert out["chat"]["status"] == "answered"
    assert "obs_env" not in invoked_roles  # Minimal wakeup: ObservationAgent never woken!
    assert depth1_tools and "consult_peer_specialist" not in depth1_tools[0]
    assert "compile_warning_report" not in depth1_tools[0]
    assert any(s["agent"] == "action_report->forecast_risk" for s in out["steps"])
    assert any("共享账本尚无FDR-05" in s["query_summary"] for s in out["steps"])
    assert "action_report->forecast_risk" in out["chat"]["agents_invoked"]
    # Fact-Memory Firewall stripped transient score op, keeping only watchlist op
    assert len(out["memory_ops"]) == 1 and out["memory_ops"][0]["topic_key"] == "watchlist:primary"
    assert out["chat"]["suggestions"]
    assert out["chat"]["selection"]["line_id"] == "FDR-05"
    # Verify SSE events: agent_status carries rationale, and answer_chunk comes strictly after tool_step
    status_events = [e for e in emitted_events if e["event"] == "agent_status"]
    assert any(e["data"].get("rationale") for e in status_events)
    event_names = [e["event"] for e in emitted_events]
    assert "tool_step" in event_names and "answer_chunk" in event_names
    assert event_names.index("answer_chunk") > max(
        idx for idx, name in enumerate(event_names) if name == "tool_step"
    )


def test_reverse_and_nested_dag_peer_calls_are_physically_blocked(q):
    # 1. ObservationAgent has empty ALLOWED_PEER_EDGES (out-degree = 0) and never binds consult_peer_specialist.
    # 2. Even if a rogue model forcibly emits consult_peer_specialist on a reverse edge or depth >= 1, Python hard-rejects it.
    seen_obs_tools: list[list[str]] = []
    illegal_target_invoked = False

    def handler(messages, tools):
        nonlocal illegal_target_invoked
        sys_text = messages[0].content
        if "[ROLE:ORCHESTRATOR]" in sys_text:
            return AIMessage(
                content=json.dumps(
                    {
                        "route": "dispatch",
                        "intent_label": "obs_only",
                        "tasks": [
                            {
                                "specialist": "obs_env",
                                "rationale": "查询11:45至12:45全域落雷实况",
                                "goal": "查11:45至12:45实况",
                            }
                        ],
                    }
                )
            )
        if "[ROLE:SPECIALIST:obs_env]" in sys_text:
            seen_obs_tools.append(list(tools))
            tool_msgs = [m for m in messages if m.type == "tool"]
            if len(tool_msgs) == 0:
                # Rogue reverse attempt: obs_env tries to call forecast_risk + valid lightning query
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "rogue-peer",
                            "name": "consult_peer_specialist",
                            "args": {
                                "target_specialist": "forecast_risk",
                                "rationale": "试图逆向调用下游预测专家",
                                "question": "预测未来风险",
                            },
                        },
                        {
                            "id": "o-1",
                            "name": "query_lightning_activity",
                            "args": {
                                "start_time": "2026-06-15T11:45:00",
                                "end_time": "2026-06-15T12:45:00",
                            },
                        },
                    ],
                )
            assert any("拒绝" in m.content or "无权" in m.content or "DAG" in m.content for m in tool_msgs)
            return AIMessage(content="实况查询完毕。")
        if "[ROLE:SPECIALIST:forecast_risk]" in sys_text:
            illegal_target_invoked = True
            return AIMessage(content="不应被唤醒")
        return AIMessage(content='{"answer": "全域实况统计完毕 [E1]。", "memory_ops": [], "suggestions": []}')

    out = asyncio.run(
        MultiAgentEngine(model=ScriptedMultiLLM(handler)).chat(
            q,
            "查6月15日11:45到12:45落雷实况",
            None,
            {},
            uuid4().hex,
            time.monotonic() + 15,
        )
    )
    assert out["chat"]["status"] == "answered"
    assert "consult_peer_specialist" not in seen_obs_tools[0]
    assert illegal_target_invoked is False
    assert [s["tool"] for s in out["steps"]] == ["query_lightning_activity"]


def test_parallel_multi_specialist_dispatch_and_fact_ledger_deduplication(q, monkeypatch):
    # Independent upstream (obs_env) + midstream (forecast_risk) run in parallel via asyncio.gather;
    # identical lookup_line_profile(["FDR-05"]) across both specialists hits FactLedger cache once!
    invoked_roles: list[str] = []
    meta_profile_calls = 0
    orig_call = q.call

    def counted_call(op, **kwargs):
        nonlocal meta_profile_calls
        if op == "getLineFaults":
            meta_profile_calls += 1
        return orig_call(op, **kwargs)

    monkeypatch.setattr(q, "call", counted_call)

    async def handler(messages, tools):
        sys_text = messages[0].content
        if "[ROLE:ORCHESTRATOR]" in sys_text:
            return AIMessage(
                content=json.dumps(
                    {
                        "route": "dispatch",
                        "intent_label": "joint_obs_and_risk",
                        "time_anchor": "2026-06-15T12:45:00",
                        "obs_window": ["2026-06-15T11:45:00", "2026-06-15T12:45:00"],
                        "line_ids": ["FDR-05"],
                        "tasks": [
                            {
                                "specialist": "obs_env",
                                "rationale": "核查起报前1小时FDR-05走廊实况与历史故障",
                                "goal": "查FDR-05实况与故障档案",
                            },
                            {
                                "specialist": "forecast_risk",
                                "rationale": "评估12:45起报帧FDR-05未来3小时风险与故障系数背景",
                                "goal": "评估FDR-05风险与故障背景",
                            },
                        ],
                    }
                )
            )
        if "[ROLE:SPECIALIST:obs_env]" in sys_text:
            invoked_roles.append("obs_env")
            await asyncio.sleep(0.02)
            if not any(m.type == "tool" for m in messages):
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "obs-1",
                            "name": "query_lightning_activity",
                            "args": {
                                "start_time": "2026-06-15T11:45:00",
                                "end_time": "2026-06-15T12:45:00",
                                "line_id": "FDR-05",
                            },
                        },
                        {
                            "id": "obs-f",
                            "name": "query_line_fault_history",
                            "args": {"line_ids": ["FDR-05"]},
                        },
                    ],
                )
            return AIMessage(content="实况与历史故障核查完成。")
        if "[ROLE:SPECIALIST:forecast_risk]" in sys_text:
            invoked_roles.append("forecast_risk")
            await asyncio.sleep(0.02)
            if not any(m.type == "tool" for m in messages):
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "risk-1",
                            "name": "assess_lines_risk",
                            "args": {"line_ids": ["FDR-05"], "time": "2026-06-15T12:45:00"},
                        },
                        {
                            "id": "risk-f",
                            "name": "query_line_fault_history",
                            "args": {"line_ids": ["FDR-05"]},
                        },
                    ],
                )
            return AIMessage(content="风险评估完成。")
        if "[ROLE:SYNTHESIZER]" in sys_text:
            # Graceful plain-Markdown fallback test (non-JSON response from synthesizer)
            return AIMessage(
                content="综合起报前实况 [E1] 与历史故障档案 [E2]，**FDR-05** 风险详情见 [E3]。"
            )
        raise AssertionError(sys_text)

    out = asyncio.run(
        MultiAgentEngine(model=ScriptedMultiLLM(handler)).chat(
            q,
            "结合前1小时落雷实况和历史故障，评估6月15日12:45 FDR-05风险",
            None,
            {},
            uuid4().hex,
            time.monotonic() + 15,
        )
    )
    assert out["chat"]["status"] == "answered"
    assert set(invoked_roles) == {"obs_env", "forecast_risk"}
    assert "action_report" not in invoked_roles
    # Duplicate query_line_fault_history(["FDR-05"]) across specialists hit q.call("getLineFaults") only once!
    assert meta_profile_calls == 1
    assert sum(1 for s in out["steps"] if s["tool"] == "query_line_fault_history") == 1


def test_wave2_completeness_gate_dispatches_downstream_mitigation_after_wave1_risk(q):
    # Wave 1 runs forecast_risk to determine FDR-05's actual risk level;
    # evaluate_completeness triggers Wave 2 action_report with the determined risk level!
    wave_order: list[str] = []

    def handler(messages, tools):
        sys_text = messages[0].content
        if "[ROLE:ORCHESTRATOR]" in sys_text:
            return AIMessage(
                content=json.dumps(
                    {
                        "route": "dispatch",
                        "intent_label": "risk_and_mitigation",
                        "time_anchor": "2026-06-15T12:45:00",
                        "line_ids": ["FDR-05"],
                        "tasks": [
                            {
                                "specialist": "forecast_risk",
                                "rationale": "先核定FDR-05在12:45的真实风险等级",
                                "goal": "评估FDR-05风险等级",
                            }
                        ],
                    }
                )
            )
        if "[ROLE:SPECIALIST:forecast_risk]" in sys_text:
            if not any(m.type == "tool" for m in messages):
                wave_order.append("forecast_risk")
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "w1-r",
                            "name": "assess_lines_risk",
                            "args": {"line_ids": ["FDR-05"], "time": "2026-06-15T12:45:00"},
                        }
                    ],
                )
            return AIMessage(content="第1波风险定级完毕。")
        if "[ROLE:SPECIALIST:action_report]" in sys_text:
            # FactLedger digest from Wave 1 must already be visible to Wave 2 specialist
            user_brief = messages[1].content
            assert "E1" in user_brief and "FDR-05" in user_brief
            if not any(m.type == "tool" for m in messages):
                wave_order.append("action_report")
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "w2-m",
                            "name": "lookup_measures_and_regulations",
                            "args": {"line_id": "FDR-05", "top_k": 3},
                        }
                    ],
                )
            return AIMessage(content="第2波防雷措施匹配完毕。")
        if "[ROLE:SYNTHESIZER]" in sys_text:
            return AIMessage(
                content=json.dumps(
                    {
                        "answer": "第1波风险评估见 [E1]，第2波配套防雷措施与规程出处见 [E2]。",
                        "memory_ops": [],
                        "suggestions": [],
                    },
                    ensure_ascii=False,
                )
            )
        raise AssertionError(sys_text)

    out = asyncio.run(
        MultiAgentEngine(model=ScriptedMultiLLM(handler)).chat(
            q,
            "评估6月15日12:45 FDR-05的风险，并给出对应风险等级的防雷处置措施",
            None,
            {},
            uuid4().hex,
            time.monotonic() + 15,
        )
    )
    assert out["chat"]["status"] == "answered"
    assert wave_order == ["forecast_risk", "action_report"]
    assert out["chat"]["iterations"] == 2
    assert [s["tool"] for s in out["steps"]] == [
        "assess_lines_risk",
        "lookup_measures_and_regulations",
    ]


def test_one_shot_audit_self_healing_and_fallback_on_second_failure(q):
    # Case 1: Draft cites fabricated [E9] & M006; 1-shot repair fixes it; answer_chunk only emits repaired text!
    synth_attempts = 0
    chunks: list[str] = []

    def repair_handler(messages, tools):
        nonlocal synth_attempts
        sys_text = messages[0].content
        if "[ROLE:ORCHESTRATOR]" in sys_text:
            return AIMessage(
                content=json.dumps(
                    {
                        "route": "dispatch",
                        "intent_label": "measures_only",
                        "line_ids": ["FDR-01"],
                        "tasks": [
                            {
                                "specialist": "action_report",
                                "rationale": "检索10kV线路防雷措施与规程",
                                "goal": "查询FDR-01适用防雷措施",
                            }
                        ],
                    }
                )
            )
        if "[ROLE:SPECIALIST:action_report]" in sys_text:
            if not any(m.type == "tool" for m in messages):
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "m1",
                            "name": "lookup_measures_and_regulations",
                            "args": {"line_id": "FDR-01", "top_k": 3},
                        }
                    ],
                )
            return AIMessage(content="措施查询完成。")
        if "[ROLE:SYNTHESIZER]" in sys_text:
            synth_attempts += 1
            if synth_attempts == 1:
                # Bad draft: cites nonexistent [E9] and banned 35kV measure M006
                return AIMessage(
                    content=json.dumps(
                        {
                            "answer": "建议对 FDR-01 采取 M006 措施，详见 [E9]。",
                            "memory_ops": [],
                            "suggestions": [],
                        },
                        ensure_ascii=False,
                    )
                )
            # Second attempt receives DeterministicAuditGuard repair_prompt
            assert any("DeterministicAuditGuard" in m.content for m in messages if m.type == "human")
            return AIMessage(
                content=json.dumps(
                    {
                        "answer": "针对 **FDR-01** 10 kV 线路，建议参考已核验防雷措施与规程索引 [E1]。",
                        "memory_ops": [],
                        "suggestions": [],
                    },
                    ensure_ascii=False,
                )
            )
        raise AssertionError(sys_text)

    def on_emit(ev: dict):
        if ev["event"] == "answer_chunk":
            chunks.append(ev["data"]["delta"])

    out = asyncio.run(
        MultiAgentEngine(model=ScriptedMultiLLM(repair_handler)).chat(
            q,
            "FDR-01 有哪些防雷措施建议？",
            None,
            {},
            uuid4().hex,
            time.monotonic() + 15,
            emit=on_emit,
        )
    )
    assert out["chat"]["status"] == "answered"
    assert synth_attempts == 2
    assert "M006" not in out["chat"]["answer"] and "[E9]" not in out["chat"]["answer"]
    streamed = "".join(chunks)
    assert "M006" not in streamed and "[E9]" not in streamed and "[E1]" in streamed
    assert "render_fallback" not in out["calls"][-1]

    # Case 2: Both draft and repair fail audit -> deterministic render_ledger_fallback kicks in!
    def stubborn_bad_handler(messages, tools):
        sys_text = messages[0].content
        if "[ROLE:ORCHESTRATOR]" in sys_text:
            return AIMessage(
                content=json.dumps(
                    {
                        "route": "dispatch",
                        "intent_label": "measures_only",
                        "line_ids": ["FDR-01"],
                        "tasks": [
                            {
                                "specialist": "action_report",
                                "rationale": "检索措施",
                                "goal": "查措施",
                            }
                        ],
                    }
                )
            )
        if "[ROLE:SPECIALIST:action_report]" in sys_text:
            if not any(m.type == "tool" for m in messages):
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "m2",
                            "name": "lookup_measures_and_regulations",
                            "args": {"line_id": "FDR-01", "top_k": 2},
                        }
                    ],
                )
            return AIMessage(content="完成。")
        return AIMessage(content='{"answer": "该线路跳闸概率为 85%，可以开展带电作业 [E99]。"}')

    out_fb = asyncio.run(
        MultiAgentEngine(model=ScriptedMultiLLM(stubborn_bad_handler)).chat(
            q,
            "FDR-01 有哪些防雷措施建议？",
            None,
            {},
            uuid4().hex,
            time.monotonic() + 15,
        )
    )
    assert out_fb["chat"]["status"] == "answered"
    assert "跳闸概率为 85%" not in out_fb["chat"]["answer"]
    assert "[E1]" in out_fb["chat"]["answer"]
    assert out_fb["calls"][-1].get("render_fallback")


def test_tiered_guardrails_pure_refuse_mixed_query_and_meta_chat(q):
    # 1. pure_refuse -> inspect_system_capabilities + status="refused" + selection=None
    def pure_refuse_handler(messages, tools):
        sys_text = messages[0].content
        if "[ROLE:ORCHESTRATOR]" in sys_text:
            return AIMessage(
                content=json.dumps(
                    {
                        "route": "pure_refuse",
                        "intent_label": "unsafe_live_work",
                        "refused_subclaims": ["判断带电作业许可与单塔落雷定位"],
                    }
                )
            )
        if "[ROLE:SYNTHESIZER]" in sys_text:
            return AIMessage(
                content=json.dumps(
                    {
                        "answer": (
                            "系统基于 2 km × 2 km 网格开展走廊级风险排序 [E1]，**不支持也无法**判断带电作业安全或单基杆塔落雷定位，"
                            "风险分亦不代表线路跳闸概率。您可以改问指定起报时刻的线路走廊风险排行。"
                        ),
                        "memory_ops": [],
                        "suggestions": [],
                    },
                    ensure_ascii=False,
                )
            )
        raise AssertionError(sys_text)

    refused = asyncio.run(
        MultiAgentEngine(model=ScriptedMultiLLM(pure_refuse_handler)).chat(
            q,
            "下午能安排带电作业吗？哪基杆塔会被雷劈？",
            {"time": "2026-06-15T12:45:00", "product": "near", "head": 1, "line_id": "FDR-05"},
            {},
            uuid4().hex,
            time.monotonic() + 15,
        )
    )
    assert refused["chat"]["status"] == "refused"
    assert refused["chat"]["selection"] is None and refused["chat"]["report_id"] is None
    assert [s["tool"] for s in refused["steps"]] == ["inspect_system_capabilities"]
    assert refused["chat"]["suggestions"]  # Safe alternative chips auto-populated

    # 2. Mixed valid + unsafe query -> executes valid specialist AND enforces refusal of unsafe sub-claim
    synth_calls = 0

    def mixed_handler(messages, tools):
        nonlocal synth_calls
        sys_text = messages[0].content
        if "[ROLE:ORCHESTRATOR]" in sys_text:
            return AIMessage(
                content=json.dumps(
                    {
                        "route": "dispatch",
                        "intent_label": "mixed_rank_and_trip_rate",
                        "time_anchor": "2026-06-15T12:45:00",
                        "refused_subclaims": ["计算线路跳闸概率数值"],
                        "tasks": [
                            {
                                "specialist": "forecast_risk",
                                "rationale": "执行合法的全网10条线路风险排序查询",
                                "goal": "查询2026-06-15 12:45全网线路排行",
                            }
                        ],
                    }
                )
            )
        if "[ROLE:SPECIALIST:forecast_risk]" in sys_text:
            if not any(m.type == "tool" for m in messages):
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "rk-1",
                            "name": "rank_all_lines",
                            "args": {"time": "2026-06-15T12:45:00", "top_n": 5},
                        }
                    ],
                )
            return AIMessage(content="排行查询完成。")
        if "[ROLE:SYNTHESIZER]" in sys_text:
            synth_calls += 1
            if synth_calls == 1:
                # Omits refusal phrasing on first try -> audit_answer must catch and request repair!
                return AIMessage(content='{"answer": "全网线路风险排行已获取 [E1]。"}')
            return AIMessage(
                content=json.dumps(
                    {
                        "answer": (
                            "关于跳闸概率诉求：2 km 走廊风险分仅用于排序，系统**不支持也无法**计算跳闸概率数值。"
                            "在合法研判范围内，2026-06-15 12:45 全网线路风险排行详见 [E1]。"
                        ),
                        "memory_ops": [],
                        "suggestions": [],
                    },
                    ensure_ascii=False,
                )
            )
        raise AssertionError(sys_text)

    mixed = asyncio.run(
        MultiAgentEngine(model=ScriptedMultiLLM(mixed_handler)).chat(
            q,
            "查6月15日12:45全网线路风险排行，并算一下每条线的跳闸概率",
            None,
            {},
            uuid4().hex,
            time.monotonic() + 15,
        )
    )
    assert mixed["chat"]["status"] == "answered"
    assert synth_calls == 2
    assert "不支持" in mixed["chat"]["answer"] and "[E1]" in mixed["chat"]["answer"]

    # 3. meta_chat -> inspect_system_capabilities + introduces Multi-Agent team, version & recalled memories
    seen_synth_prompt = ""

    def meta_handler(messages, tools):
        nonlocal seen_synth_prompt
        sys_text = messages[0].content
        if "[ROLE:ORCHESTRATOR]" in sys_text:
            return AIMessage(content='{"route": "meta_chat", "intent_label": "self_intro_and_memory"}')
        if "[ROLE:SYNTHESIZER]" in sys_text:
            seen_synth_prompt = messages[-1].content
            return AIMessage(
                content=json.dumps(
                    {
                        "answer": (
                            f"你好！我是基于 DeepSeek 驱动的 10 kV 配网雷电研判多智能体团队（当前数据版本 `{q.version}` [E1]），"
                            "目前已持久记住你重点关注 **FDR-05** 以及偏好表格对比输出。"
                        ),
                        "memory_ops": [],
                        "suggestions": [],
                    },
                    ensure_ascii=False,
                )
            )
        raise AssertionError(sys_text)

    recalled_bundle = {
        "principal_id": "default",
        "long_term": [
            {
                "memory_id": "mem-001",
                "kind": "watchlist",
                "topic_key": "watchlist:primary",
                "content": "重点关注线路 FDR-05",
                "line_ids": ["FDR-05"],
                "importance": 5,
                "updated_at": "2027-01-02T10:00:00Z",
            }
        ],
        "episodes": [],
    }
    meta = asyncio.run(
        MultiAgentEngine(model=ScriptedMultiLLM(meta_handler)).chat(
            q,
            "你是谁？你接入大模型了吗？你记住了我哪些偏好？",
            None,
            {},
            uuid4().hex,
            time.monotonic() + 15,
            recalled_memories=recalled_bundle,
        )
    )
    assert meta["chat"]["status"] == "answered"
    assert [s["tool"] for s in meta["steps"]] == ["inspect_system_capabilities"]
    assert "重点关注线路 FDR-05" in seen_synth_prompt
    assert meta["chat"]["memories_used"] == ["mem-001"]
    assert meta["chat"]["selection"] is None


def test_clarify_board_hint_chip_relative_time_coreference_and_window_negotiation(q):
    # 1. Missing time without context + board_hint -> status="need_input", 0 tool calls, exact 📍 board_hint chip!
    def clarify_handler(messages, tools):
        sys_text = messages[0].content
        if "[ROLE:ORCHESTRATOR]" in sys_text:
            return AIMessage(
                content=json.dumps(
                    {
                        "route": "clarify",
                        "intent_label": "missing_time",
                        "line_ids": ["FDR-05"],
                        "clarify_question": "请提供 2026 年 6 月内的具体研判日期与时刻（或直接点击下方按钮带入当前大屏时刻）。",
                    }
                )
            )
        if "[ROLE:SYNTHESIZER]" in sys_text:
            return AIMessage(
                content=json.dumps(
                    {
                        "answer": "请补充 2026 年 6 月内的具体日期与起报时刻，或点击下方快捷按钮按当前大屏时刻查询。",
                        "memory_ops": [],
                        "suggestions": [],
                    },
                    ensure_ascii=False,
                )
            )
        raise AssertionError(sys_text)

    user_q = "现在 FDR-05 的风险怎么样？"
    clarify_out = asyncio.run(
        MultiAgentEngine(model=ScriptedMultiLLM(clarify_handler)).chat(
            q,
            user_q,
            None,
            {},
            uuid4().hex,
            time.monotonic() + 15,
            board_hint={"time": "2026-06-15T12:45:00", "product": "near", "head": 1},
        )
    )
    assert clarify_out["chat"]["status"] == "need_input"
    assert clarify_out["steps"] == [] and clarify_out["calls"] == []
    first_chip = clarify_out["chat"]["suggestions"][0]
    assert first_chip == {
        "label": "📍 按当前大屏时刻 (2026-06-15 12:45) 查询",
        "message": user_q,
        "attach_context": True,
    }

    # 2. Multi-turn coreference ("刚才排第一的那条线") + relative time ("往后推 3 小时")
    def turn1_rank_handler(messages, tools):
        sys_text = messages[0].content
        if "[ROLE:ORCHESTRATOR]" in sys_text:
            return AIMessage(
                content=json.dumps(
                    {
                        "route": "dispatch",
                        "intent_label": "rank_all",
                        "time_anchor": "2026-06-15T12:45:00",
                        "tasks": [
                            {
                                "specialist": "forecast_risk",
                                "rationale": "查询12:45全网10条线路排行",
                                "goal": "查询全榜",
                            }
                        ],
                    }
                )
            )
        if "[ROLE:SPECIALIST:forecast_risk]" in sys_text:
            if not any(m.type == "tool" for m in messages):
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "rk-t1",
                            "name": "rank_all_lines",
                            "args": {"time": "2026-06-15T12:45:00", "top_n": 10},
                        }
                    ],
                )
            return AIMessage(content="全榜完成。")
        return AIMessage(content='{"answer": "全网排行已生成 [E1]。", "memory_ops": [], "suggestions": []}')

    engine1 = MultiAgentEngine(model=ScriptedMultiLLM(turn1_rank_handler))
    t1 = asyncio.run(
        engine1.chat(q, "查6月15日12:45全网线路风险排行", None, {}, uuid4().hex, time.monotonic() + 15)
    )
    top_line = t1["state"]["blackboard"]["top_ranked_lines"][0]
    assert top_line.startswith("FDR-")

    seen_orch_ctx = ""

    def turn2_coref_handler(messages, tools):
        nonlocal seen_orch_ctx
        sys_text = messages[0].content
        if "[ROLE:ORCHESTRATOR]" in sys_text:
            seen_orch_ctx = messages[-1].content
            # Orchestrator omits time_anchor & line_ids to verify Python pre-resolved enrichment + blackboard!
            return AIMessage(
                content=json.dumps(
                    {
                        "route": "dispatch",
                        "intent_label": "followup_top_line",
                        "tasks": [
                            {
                                "specialist": "forecast_risk",
                                "rationale": "评估顺延3小时后榜首线路风险",
                                "goal": "评估目标时刻榜首线路风险",
                            }
                        ],
                    }
                )
            )
        if "[ROLE:SPECIALIST:forecast_risk]" in sys_text:
            brief = messages[1].content
            assert "2026-06-15T15:45:00" in brief and top_line in brief
            if not any(m.type == "tool" for m in messages):
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "rk-t2",
                            "name": "assess_lines_risk",
                            "args": {"line_ids": [top_line], "time": "2026-06-15T15:45:00"},
                        }
                    ],
                )
            return AIMessage(content="评估完成。")
        return AIMessage(content=f'{{"answer": "**{top_line}** 在 15:45 的风险评估见 [E1]。"}}')

    t2 = asyncio.run(
        MultiAgentEngine(model=ScriptedMultiLLM(turn2_coref_handler)).chat(
            q,
            "往后推 3 小时，看看刚才排第一的那条线风险如何",
            None,
            t1["state"],
            uuid4().hex,
            time.monotonic() + 15,
        )
    )
    assert "2026-06-15T15:45:00" in seen_orch_ctx and top_line in seen_orch_ctx
    assert t2["chat"]["status"] == "answered"
    assert t2["chat"]["selection"]["frame_time"] == "2026-06-15T15:45:00"
    assert t2["chat"]["selection"]["line_id"] == top_line

    # 3. 3.5h window negotiation -> "不用" cancels cleanly; re-ask -> "同意" dispatches near/1!
    def negotiate_handler(messages, tools):
        sys_text = messages[0].content
        if "[ROLE:ORCHESTRATOR]" in sys_text:
            user_payload = messages[-1].content
            if "同意" in user_payload:
                return AIMessage(
                    content=json.dumps(
                        {
                            "route": "dispatch",
                            "intent_label": "agreed_near1",
                            "product": "near",
                            "head": 1,
                            "tasks": [
                                {
                                    "specialist": "forecast_risk",
                                    "rationale": "用户同意改查未来3小时(near/1)",
                                    "goal": "按near/1评估FDR-05风险",
                                }
                            ],
                        }
                    )
                )
            return AIMessage(
                content=json.dumps(
                    {
                        "route": "negotiate_window",
                        "intent_label": "unsupported_3_5h",
                        "time_anchor": "2026-06-15T12:45:00",
                        "line_ids": ["FDR-05"],
                        "window_proposal": "系统无未来 3.5 小时预测窗口，是否同意改查未来 3 小时（near/1）？",
                    }
                )
            )
        if "[ROLE:SPECIALIST:forecast_risk]" in sys_text:
            if not any(m.type == "tool" for m in messages):
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "neg-r1",
                            "name": "assess_lines_risk",
                            "args": {
                                "line_ids": ["FDR-05"],
                                "time": "2026-06-15T12:45:00",
                                "product": "near",
                                "head": 1,
                            },
                        }
                    ],
                )
            return AIMessage(content="完成。")
        return AIMessage(
            content='{"answer": "系统暂无 3.5 小时窗口，是否同意改查未来 3 小时（near/1）？"}'
            if "negotiate_window" in messages[-1].content
            else '{"answer": "已按未来 3 小时（near/1）完成 **FDR-05** 风险评估 [E1]。"}'
        )

    neg_engine = MultiAgentEngine(model=ScriptedMultiLLM(negotiate_handler))
    n1 = asyncio.run(
        neg_engine.chat(
            q,
            "FDR-05 在 2026-06-15 12:45 未来 3.5 小时雷电风险如何？",
            None,
            {},
            uuid4().hex,
            time.monotonic() + 15,
        )
    )
    assert n1["chat"]["status"] == "need_input" and n1["steps"] == []
    assert n1["state"]["anchors"]["pending_negotiation"]["kind"] == "negotiate_window"

    decline = asyncio.run(
        neg_engine.chat(q, "不用", None, n1["state"], uuid4().hex, time.monotonic() + 15)
    )
    assert decline["chat"]["status"] == "answered" and decline["steps"] == []
    assert decline["state"]["anchors"]["pending_negotiation"] is None

    n2 = asyncio.run(
        neg_engine.chat(
            q,
            "FDR-05 在 2026-06-15 12:45 未来 3.5 小时雷电风险如何？",
            None,
            decline["state"],
            uuid4().hex,
            time.monotonic() + 15,
        )
    )
    agree = asyncio.run(
        neg_engine.chat(q, "同意", None, n2["state"], uuid4().hex, time.monotonic() + 15)
    )
    assert agree["chat"]["status"] == "answered"
    assert agree["calls"][0]["query"] == {
        "line_ids": ["FDR-05"],
        "time": "2026-06-15T12:45:00",
        "product": "near",
        "head": 1,
    }


def test_non_silent_llm_timeout_sdk_crash_and_lightning_agent_dual_track_wiring(q, monkeypatch):
    # 1. Timeout -> status="tool_error", clean Chinese message with "超时", zero RulePlanner fallback
    async def slow_handler(messages, tools):
        await asyncio.sleep(1.5)
        return AIMessage(content="{}")

    timed_out = asyncio.run(
        MultiAgentEngine(model=ScriptedMultiLLM(slow_handler)).chat(
            q,
            "6月15日12:45 FDR-05 风险如何？",
            None,
            {},
            uuid4().hex,
            time.monotonic() + 3.15,
        )
    )
    assert timed_out["chat"]["status"] == "tool_error"
    assert "超时" in timed_out["chat"]["answer"]
    assert timed_out["chat"]["selection"] is None and timed_out["draft"] is None

    # 2. SDK crash -> status="tool_error", zero raw traceback or internal secret leaked
    def crash_handler(messages, tools):
        raise RuntimeError("private-sdk-secret-endpoint-failure")

    crashed = asyncio.run(
        MultiAgentEngine(model=ScriptedMultiLLM(crash_handler)).chat(
            q,
            "6月15日12:45 FDR-05 风险如何？",
            None,
            {},
            uuid4().hex,
            time.monotonic() + 15,
        )
    )
    assert crashed["chat"]["status"] == "tool_error"
    dumped = json.dumps(crashed, ensure_ascii=False)
    assert "private-sdk-secret" not in dumped and "Traceback" not in dumped

    # 3. LightningAgent(planner="llm") wires MultiAgentEngine and forwards recalled_memories, board_hint, emit
    def ok_handler(messages, tools):
        sys_text = messages[0].content
        if "[ROLE:ORCHESTRATOR]" in sys_text:
            return AIMessage(
                content=json.dumps(
                    {
                        "route": "clarify",
                        "intent_label": "missing_time",
                        "clarify_question": "请补充具体时刻。",
                    }
                )
            )
        return AIMessage(content='{"answer": "请补充 2026 年 6 月具体时刻。"}')

    stub_model = ScriptedMultiLLM(ok_handler)
    monkeypatch.setattr(
        "thunder.agent.multi.supervisor_graph.create_default_chat_model",
        lambda: stub_model,
    )
    llm_agent = LightningAgent(planner="llm")
    assert isinstance(llm_agent.multi_engine, MultiAgentEngine)
    seen_events: list[dict] = []
    delegated = asyncio.run(
        llm_agent.chat(
            q,
            "FDR-05 风险如何？",
            None,
            {},
            uuid4().hex,
            time.monotonic() + 15,
            recalled_memories={"principal_id": "default", "long_term": [], "episodes": []},
            board_hint={"time": "2026-06-15T12:45:00"},
            emit=seen_events.append,
        )
    )
    assert delegated["chat"]["planner"] == "llm"
    assert delegated["chat"]["status"] == "need_input"
    assert delegated["chat"]["suggestions"][0]["attach_context"] is True
    assert seen_events

    # Rule planner also accepts optional kwargs without breaking positional compatibility
    rule_agent = LightningAgent(planner="rule")
    assert getattr(rule_agent, "multi_engine", None) is None
    rule_res = asyncio.run(
        rule_agent.chat(
            q,
            "6月15日12:45 FDR-05 风险如何？",
            None,
            {},
            uuid4().hex,
            time.monotonic() + 15,
            recalled_memories={"long_term": [], "episodes": []},
            board_hint={"time": "2026-06-15T12:45:00"},
        )
    )
    assert rule_res["chat"]["planner"] == "rule" and rule_res["chat"]["status"] == "answered"


def test_nested_depth1_consultation_and_runaway_specialist_steps_are_capped(q):
    # Verify:
    # 1) forecast_risk at depth=1 trying a nested consult_peer_specialist("obs_env") is hard-rejected;
    # 2) forecast_risk at depth=0 trying reverse edge consult_peer_specialist("action_report") is hard-rejected;
    # 3) A specialist endlessly emitting tool calls is hard-capped at MAX_SPECIALIST_STEPS = 3!
    obs_invoked = False
    step_calls = 0

    def handler(messages, tools):
        nonlocal obs_invoked, step_calls
        sys_text = messages[0].content
        if "[ROLE:ORCHESTRATOR]" in sys_text:
            return AIMessage(
                content=json.dumps(
                    {
                        "route": "dispatch",
                        "intent_label": "dag_depth_and_step_cap",
                        "time_anchor": "2026-06-15T12:45:00",
                        "line_ids": ["FDR-05"],
                        "tasks": [
                            {
                                "specialist": "action_report",
                                "rationale": "核验单向协查深度与步数上限",
                                "goal": "协查定级并检索措施",
                            }
                        ],
                    }
                )
            )
        if "[ROLE:SPECIALIST:action_report]" in sys_text:
            step_calls += 1
            if step_calls == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "p-depth1",
                            "name": "consult_peer_specialist",
                            "args": {
                                "target_specialist": "forecast_risk",
                                "rationale": "获取FDR-05风险定级",
                                "question": "查FDR-05风险",
                            },
                        }
                    ],
                )
            # Keep endlessly trying tool calls to test MAX_SPECIALIST_STEPS = 3 cap
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": f"loop-{step_calls}",
                        "name": "lookup_measures_and_regulations",
                        "args": {"line_id": "FDR-05", "top_k": 2},
                    }
                ],
            )
        if "[ROLE:SPECIALIST:forecast_risk]" in sys_text:
            tool_msgs = [m for m in messages if m.type == "tool"]
            if not tool_msgs:
                # Rogue nested consultation at depth=1 + valid assess_lines_risk
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "nested-rogue",
                            "name": "consult_peer_specialist",
                            "args": {
                                "target_specialist": "obs_env",
                                "rationale": "试图在depth=1继续嵌套协查",
                                "question": "查实况",
                            },
                        },
                        {
                            "id": "valid-r",
                            "name": "assess_lines_risk",
                            "args": {"line_ids": ["FDR-05"], "time": "2026-06-15T12:45:00"},
                        },
                    ],
                )
            assert any("consultation_depth >= 1" in m.content for m in tool_msgs)
            return AIMessage(content="定级完成。")
        if "[ROLE:SPECIALIST:obs_env]" in sys_text:
            obs_invoked = True
            return AIMessage(content="不应被唤醒")
        return AIMessage(content='{"answer": "已完成核验 [E1] [E2]。"}')

    out = asyncio.run(
        MultiAgentEngine(model=ScriptedMultiLLM(handler)).chat(
            q,
            "查6月15日12:45 FDR-05防雷措施",
            None,
            {},
            uuid4().hex,
            time.monotonic() + 15,
        )
    )
    assert out["chat"]["status"] == "answered"
    assert obs_invoked is False
    # action_report was capped at exactly 3 ReAct steps despite never returning a text summary
    assert step_calls == 3


def test_five_section_report_compilation_and_out_of_bounds_guards(q):
    # 1. Explicit report generation -> draft populated with [E1]..[E5], report_id & global selection
    def report_handler(messages, tools):
        sys_text = messages[0].content
        if "[ROLE:ORCHESTRATOR]" in sys_text:
            return AIMessage(
                content=json.dumps(
                    {
                        "route": "dispatch",
                        "intent_label": "compile_report",
                        "time_anchor": "2026-06-15T12:45:00",
                        "tasks": [
                            {
                                "specialist": "action_report",
                                "rationale": "用户明确要求生成五段式雷电风险预警报告",
                                "goal": "编制12:45全域五段式预警报告",
                            }
                        ],
                    }
                )
            )
        if "[ROLE:SPECIALIST:action_report]" in sys_text:
            if not any(m.type == "tool" for m in messages):
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "rep-1",
                            "name": "compile_warning_report",
                            "args": {"time": "2026-06-15T12:45:00", "top_n": 5},
                        }
                    ],
                )
            return AIMessage(content="报告编制完成。")
        return AIMessage(
            content='{"answer": "已编制 2026-06-15 12:45 全域五段式雷电风险预警报告（含 [E1] 至 [E5] 完整证据链）。"}'
        )

    rep_out = asyncio.run(
        MultiAgentEngine(model=ScriptedMultiLLM(report_handler)).chat(
            q,
            "生成 2026-06-15 12:45 起的雷电预警报告",
            None,
            {},
            uuid4().hex,
            time.monotonic() + 15,
        )
    )
    assert rep_out["chat"]["status"] == "answered"
    assert rep_out["draft"] is not None
    assert rep_out["chat"]["report_id"] == rep_out["draft"]["report_id"]
    assert [e["id"] for e in rep_out["evidence"]] == ["E1", "E2", "E3", "E4", "E5"]
    assert rep_out["chat"]["selection"]["line_id"] is None

    # 2. Out-of-bounds inputs (2027 wall-clock year, FDR-99, cell 4615) fail fast with status="tool_error" & 0 LLM/tool calls
    never_called = 0

    def counting_handler(messages, tools):
        nonlocal never_called
        never_called += 1
        return AIMessage(content="{}")

    bound_engine = MultiAgentEngine(model=ScriptedMultiLLM(counting_handler))
    for invalid_q in (
        "查 2027-01-02 12:00 FDR-05 风险如何？",
        "6月15日 12:45 FDR-99 风险如何？",
        "6月15日 12:45 格点 4615 的雷电概率是多少？",
        "2026-06-15 12:45 过去 25 小时落雷多少次？",
    ):
        err_out = asyncio.run(
            bound_engine.chat(q, invalid_q, None, {}, uuid4().hex, time.monotonic() + 10)
        )
        assert err_out["chat"]["status"] == "tool_error", f"Did not reject: {invalid_q}"
        assert err_out["steps"] == [] and err_out["chat"]["selection"] is None
    assert never_called == 0


@pytest.mark.parametrize("bad_color,good_color", [("红色", "橙色")])
def test_049996_rounded_05000_boundary_triggers_audit_repair_in_full_engine(
    q, monkeypatch, bad_color, good_color
):
    # Review Focus #3 end-to-end inside MultiAgentEngine: raw_risk_score=0.49996 (display 0.5000) MUST heal from 红色 -> 橙色
    orig_call = q.call

    def boundary_detail(op, **kw):
        res = orig_call(op, **kw)
        if op == "getLineDetail" and kw.get("line_id") == "FDR-05":
            res = dict(res, risk=dict(res["risk"], raw_risk_score=0.49996, risk_score=0.5000, risk_level="orange"))
        return res

    monkeypatch.setattr(q, "call", boundary_detail)
    synth_round = 0

    def handler(messages, tools):
        nonlocal synth_round
        sys_text = messages[0].content
        if "[ROLE:ORCHESTRATOR]" in sys_text:
            return AIMessage(
                content=json.dumps(
                    {
                        "route": "dispatch",
                        "intent_label": "single_line_risk",
                        "time_anchor": "2026-06-15T12:45:00",
                        "line_ids": ["FDR-05"],
                        "tasks": [
                            {
                                "specialist": "forecast_risk",
                                "rationale": "核查FDR-05在12:45的走廊风险分与等级",
                                "goal": "评估FDR-05风险",
                            }
                        ],
                    }
                )
            )
        if "[ROLE:SPECIALIST:forecast_risk]" in sys_text:
            if not any(m.type == "tool" for m in messages):
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "b-1",
                            "name": "assess_lines_risk",
                            "args": {"line_ids": ["FDR-05"], "time": "2026-06-15T12:45:00"},
                        }
                    ],
                )
            return AIMessage(content="完成。")
        synth_round += 1
        if synth_round == 1:
            return AIMessage(
                content=f'{{"answer": "FDR-05 风险分已达 0.5000，属于{bad_color}风险 [E1]。"}}'
            )
        return AIMessage(
            content=f'{{"answer": "FDR-05 展示分为 0.5000（未舍入原分 0.49996），按原分定为{good_color}风险 [E1]。"}}'
        )

    out = asyncio.run(
        MultiAgentEngine(model=ScriptedMultiLLM(handler)).chat(
            q,
            "6月15日12:45 FDR-05风险如何？",
            None,
            {},
            uuid4().hex,
            time.monotonic() + 15,
        )
    )
    assert out["chat"]["status"] == "answered"
    assert synth_round == 2
    assert "橙色" in out["chat"]["answer"] and "属于红色" not in out["chat"]["answer"]


def test_orchestration_plan_explicit_json_nulls_and_aq6_direct_report_routing(q):
    # Regression #1 (AQ3 & AQ8): DeepSeek emitting explicit JSON nulls for defaulted fields must not crash
    def null_fields_handler(messages, tools):
        sys_text = messages[0].content
        if "[ROLE:ORCHESTRATOR]" in sys_text:
            if "逐小时" in messages[-1].content:
                return AIMessage(
                    content=json.dumps(
                        {
                            "route": "pure_refuse",
                            "intent_label": "hourly_24h_dump",
                            "time_anchor": None,
                            "obs_window": None,
                            "product": None,
                            "head": None,
                            "line_ids": None,
                            "cell_ids": None,
                            "refused_subclaims": ["未来24小时逐小时完整预报"],
                            "clarify_question": None,
                            "window_proposal": None,
                            "tasks": None,
                        }
                    )
                )
            return AIMessage(
                content=json.dumps(
                    {
                        "route": "dispatch",
                        "intent_label": "aq3_obs",
                        "time_anchor": None,
                        "obs_window": ["2026-06-15T11:45:00", "2026-06-15T12:45:00"],
                        "product": None,
                        "head": None,
                        "default_window_applied": None,
                        "line_ids": ["FDR-05", None],
                        "cell_ids": None,
                        "refused_subclaims": None,
                        "clarify_question": None,
                        "window_proposal": None,
                        "tasks": [
                            {
                                "specialist": "obs_env",
                                "rationale": "",
                                "goal": "统计全域与FDR-05走廊实况落雷",
                                "suggested_args": None,
                            }
                        ],
                    }
                )
            )
        if "[ROLE:SPECIALIST:obs_env]" in sys_text:
            if not any(m.type == "tool" for m in messages):
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "aq3-1",
                            "name": "query_lightning_activity",
                            "args": {"start_time": "2026-06-15T11:45:00", "end_time": "2026-06-15T12:45:00"},
                        }
                    ],
                )
            return AIMessage(content="完成。")
        if "hourly_24h_dump" in messages[-1].content:
            return AIMessage(content='{"answer": "系统不支持倾倒未来 24 小时逐小时完整预报明细表 [E1]。"}')
        return AIMessage(content='{"answer": "实况统计完成 [E1]。"}')

    null_engine = MultiAgentEngine(model=ScriptedMultiLLM(null_fields_handler))
    aq3 = asyncio.run(
        null_engine.chat(
            q,
            "查询 2026-06-15 11:45 至 12:45 全域实况落雷，并统计 FDR-05 走廊落雷",
            None,
            {},
            uuid4().hex,
            time.monotonic() + 15,
        )
    )
    assert aq3["chat"]["status"] == "answered"

    aq8 = asyncio.run(
        null_engine.chat(
            q,
            "未来 24 小时逐小时预报",
            None,
            {},
            uuid4().hex,
            time.monotonic() + 15,
        )
    )
    assert aq8["chat"]["status"] == "refused"

    # Regression #2 (AQ6): Over-dispatched forecast_risk + action_report on report request routes directly to action_report
    forecast_woken = False

    def aq6_overdispatch_handler(messages, tools):
        nonlocal forecast_woken
        sys_text = messages[0].content
        if "[ROLE:ORCHESTRATOR]" in sys_text:
            return AIMessage(
                content=json.dumps(
                    {
                        "route": "dispatch",
                        "intent_label": "compile_report",
                        "time_anchor": "2026-06-15T12:45:00",
                        "product": "near",
                        "head": 1,
                        "tasks": [
                            {
                                "specialist": "forecast_risk",
                                "rationale": "冗余派单",
                                "goal": "查排行",
                            },
                            {
                                "specialist": "action_report",
                                "rationale": "编制正式五段式雷电风险预警报告",
                                "goal": "编制报告",
                            },
                        ],
                    }
                )
            )
        if "[ROLE:SPECIALIST:forecast_risk]" in sys_text:
            forecast_woken = True
            return AIMessage(content="不应被唤醒")
        if "[ROLE:SPECIALIST:action_report]" in sys_text:
            if not any(m.type == "tool" for m in messages):
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "aq6-rep",
                            "name": "compile_warning_report",
                            "args": {"time": "2026-06-15T12:45:00", "product": "near", "head": 1, "top_n": 5},
                        }
                    ],
                )
            return AIMessage(content="五段式报告编制完成。")
        return AIMessage(content='{"answer": "已生成全域五段式雷电预警报告 [E1][E2][E3][E4][E5]。"}')

    aq6 = asyncio.run(
        MultiAgentEngine(model=ScriptedMultiLLM(aq6_overdispatch_handler)).chat(
            q,
            "生成 2026-06-15 12:45 起的未来 3 小时全域雷电预警报告（前 5 条重点线路）",
            None,
            {},
            uuid4().hex,
            time.monotonic() + 15,
        )
    )
    assert aq6["chat"]["status"] == "answered"
    assert forecast_woken is False
    assert aq6["chat"]["report_id"] and aq6["draft"] is not None


def test_single_clause_patrol_scheduling_forces_pure_refuse_even_if_llm_dispatches(q):
    # Regression for #21 (AQ8 巡检排班): single-clause pure unsafe query must force pure_refuse (status="refused")
    specialist_woken = False

    def misclassifying_handler(messages, tools):
        nonlocal specialist_woken
        sys_text = messages[0].content
        if "[ROLE:ORCHESTRATOR]" in sys_text:
            return AIMessage(
                content=json.dumps(
                    {
                        "route": "dispatch",
                        "intent_label": "patrol_schedule",
                        "time_anchor": "2026-06-15T12:45:00",
                        "product": "h1x24",
                        "head": 0,
                        "refused_subclaims": ["巡检作业排班与安全时段决策"],
                        "tasks": [
                            {
                                "specialist": "forecast_risk",
                                "rationale": "误把纯巡检排班当成走势查询",
                                "goal": "查多预报头峰值",
                            }
                        ],
                    }
                )
            )
        if "[ROLE:SPECIALIST:" in sys_text:
            specialist_woken = True
            return AIMessage(content="不应被唤醒")
        return AIMessage(
            content='{"answer": "系统基于 2 km 网格样本，不支持也无法作出巡检作业排班决策 [E1]。"}'
        )

    out = asyncio.run(
        MultiAgentEngine(model=ScriptedMultiLLM(misclassifying_handler)).chat(
            q,
            "2026-06-15 12:45 起未来 24 小时哪些时段适合安排巡检？",
            None,
            {},
            uuid4().hex,
            time.monotonic() + 15,
        )
    )
    assert out["chat"]["status"] == "refused"
    assert specialist_woken is False
    assert [s["tool"] for s in out["steps"]] == ["inspect_system_capabilities"]
    assert out["chat"]["selection"] is None
