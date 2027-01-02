"""Tests for verified SSE /api/chat/stream, idempotent replay, disconnect rollback, and /api/memories."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from contextlib import closing
from types import SimpleNamespace

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from server.main import create_app
from server.routes.sessions import validate as validate_turn
from tests.server.fixtures import make_release
from thunder.agent.graph import LightningAgent
from thunder.agent.multi.supervisor_graph import MultiAgentEngine
from thunder.application.turns import execute, execute_report_stream, execute_stream
from thunder.storage.sqlite import AgentStore, Lease

T = {"time": "2026-06-15T12:45:00", "product": "near", "head": 1}


def parse_sse_events(raw_text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in raw_text.replace("\r\n", "\n").split("\n\n"):
        lines = [line for line in block.split("\n") if line and not line.startswith(":")]
        if not lines:
            continue
        ev_name = "message"
        data_lines: list[str] = []
        for line in lines:
            if line.startswith("event:"):
                ev_name = line[6:].strip()
            elif line.startswith("data:"):
                rest = line[5:]
                data_lines.append(rest[1:] if rest.startswith(" ") else rest)
        if data_lines:
            events.append((ev_name, json.loads("\n".join(data_lines))))
    return events


class ScriptedMultiLLM:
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
        return self.handler(messages, self.bound_tool_names)


def make_llm_env(tmp_path, monkeypatch):
    root = tmp_path / "artifacts"
    path = make_release(root)
    db_path = tmp_path / "db.sqlite3"
    for key, value in {
        "LIGHTNING_RELEASE": path,
        "THUNDER_ARTIFACTS_DIR": root,
        "THUNDER_ALLOW_FIXTURE": 1,
        "THUNDER_RESULTS_DIR": tmp_path,
        "AGENT_DB_PATH": db_path,
        "ALLOW_CSV_FALLBACK": "false",
        "PLANNER": "rule",
    }.items():
        monkeypatch.setenv(key, str(value))
    return db_path


def build_scripted_agent():
    llm_calls = {"count": 0}

    def handler(messages, tools):
        llm_calls["count"] += 1
        sys_text = messages[0].content
        if "[ROLE:ORCHESTRATOR]" in sys_text:
            return AIMessage(
                content=json.dumps(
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
                                "rationale": "用户询问FDR-05防雷处置，需结合当前风险等级匹配措施",
                                "goal": "核实FDR-05在12:45的风险等级并检索10kV防雷措施",
                            }
                        ],
                    },
                    ensure_ascii=False,
                )
            )
        if "[ROLE:SPECIALIST:action_report]" in sys_text:
            tool_count = sum(1 for m in messages if m.type == "tool")
            if tool_count == 0:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "peer-1",
                            "name": "consult_peer_specialist",
                            "args": {
                                "target_specialist": "forecast_risk",
                                "rationale": "账本尚无FDR-05风险等级，需单向协查上游风险专家",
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
            return AIMessage(content="已完成协查定级与10kV措施检索。")
        if "[ROLE:SPECIALIST:forecast_risk]" in sys_text:
            if not any(m.type == "tool" for m in messages):
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "r-1",
                            "name": "assess_lines_risk",
                            "args": {
                                "line_ids": ["FDR-05"],
                                "time": "2026-06-15T12:45:00",
                            },
                        }
                    ],
                )
            return AIMessage(content="已返回FDR-05风险评估证据。")
        if "[ROLE:SYNTHESIZER]" in sys_text:
            user_text = "\n".join(str(m.content) for m in messages if m.type == "human")
            mem_ops = (
                [
                    {
                        "kind": "watchlist",
                        "topic_key": "watchlist:primary",
                        "content": "重点关注线路 FDR-05 与 FDR-07",
                        "line_ids": ["FDR-05", "FDR-07"],
                        "importance": 5,
                    }
                ]
                if "记住" in user_text
                else []
            )
            return AIMessage(
                content=json.dumps(
                    {
                        "answer": "经多智能体协同核查，**FDR-05** 风险评估见 [E1]，适用 10 kV 防雷措施见 [E2]。",
                        "memory_ops": mem_ops,
                        "suggestions": [
                            {
                                "label": "查看历史故障",
                                "message": "FDR-05历史上有哪些雷击故障？",
                                "attach_context": False,
                            }
                        ],
                    },
                    ensure_ascii=False,
                )
            )
        raise AssertionError(f"Unexpected prompt: {sys_text[:120]}")

    engine = MultiAgentEngine(model=ScriptedMultiLLM(handler))
    return LightningAgent(planner=engine), llm_calls


def test_sse_chat_stream_events_idempotency_and_cross_session_memories(tmp_path, monkeypatch):
    make_llm_env(tmp_path, monkeypatch)
    agent, llm_calls = build_scripted_agent()

    with TestClient(create_app()) as client:
        client.app.state.agent = agent
        client.app.state.planner = "llm"

        meta = client.get("/api/meta").json()
        assert meta["planner"] == "llm"
        assert {"chat", "chatStream", "listMemories", "deleteMemory"} <= set(meta["features"])

        payload = {
            "session_id": "sess-stream-1",
            "message": "记住我重点盯FDR-05和FDR-07，查6月15日12:45 FDR-05该采取什么措施",
            "board_hint": dict(T, line_id="FDR-05"),
            "client_message_id": "cmsg-1",
        }
        headers = {
            "X-Session-Id": "sess-stream-1",
            "Idempotency-Key": "idem-stream-1",
        }
        res = client.post(
            f"/api/chat/stream?expected_version={meta['version']}",
            json=payload,
            headers=headers,
        )
        assert res.status_code == 200
        assert "text/event-stream" in res.headers["content-type"]

        events = parse_sse_events(res.text)
        names = [name for name, _ in events]
        assert "agent_status" in names
        assert "tool_step" in names
        assert "thread_node" in names
        assert names.count("answer_chunk") == 1
        assert names[-1] == "done"

        thread_nodes = [data for name, data in events if name == "thread_node"]
        node_types = [n["node_type"] for n in thread_nodes]
        for expected_node in ("memory_plan", "peer_fork", "dataset_using", "specialist_step", "audit_pass"):
            assert expected_node in node_types, node_types

        # Rationale and peer consultation must be surfaced in live agent_status events
        statuses = [data for name, data in events if name == "agent_status"]
        assert any(s.get("rationale") for s in statuses)
        assert any(s.get("phase") == "peer_consultation" and s.get("target") == "forecast_risk" for s in statuses)

        # Tool steps stream v2 tool names cleanly
        tool_steps = [data for name, data in events if name == "tool_step"]
        assert [s["tool"] for s in tool_steps] == [
            "assess_lines_risk",
            "lookup_measures_and_regulations",
        ]

        done_chat = events[-1][1]
        assert done_chat["status"] == "answered"
        assert done_chat["planner"] == "llm"
        assert done_chat["suggestions"][0]["label"] == "查看历史故障"
        assert "action_report->forecast_risk" in done_chat["agents_invoked"]
        first_call_count = llm_calls["count"]
        assert first_call_count > 0

        # Saved trace validates v2 TraceStep tool literals via GET /api/traces/{trace_id}
        trace_res = client.get(
            f"/api/traces/{done_chat['trace_id']}",
            headers={"X-Session-Id": "sess-stream-1"},
        )
        assert trace_res.status_code == 200
        assert [s["tool"] for s in trace_res.json()["steps"]] == [
            "assess_lines_risk",
            "lookup_measures_and_regulations",
        ]

        # Review Focus #5: Idempotent retry on /api/chat/stream replays `done` with 0 extra LLM calls
        retry_res = client.post(
            f"/api/chat/stream?expected_version={meta['version']}",
            json=payload,
            headers=headers,
        )
        assert retry_res.status_code == 200
        retry_events = parse_sse_events(retry_res.text)
        assert retry_events == [("done", done_chat)]
        assert llm_calls["count"] == first_call_count

        # Pre-stream conflict errors return HTTP 409 JSON (never HTTP 200 SSE)
        conflict_res = client.post(
            "/api/chat/stream",
            json={**payload, "message": "篡改同幂等键的问题"},
            headers=headers,
        )
        assert conflict_res.status_code == 409
        assert conflict_res.json()["code"] == "IDEMPOTENCY_CONFLICT"

        stale_res = client.post(
            "/api/chat/stream?expected_version=stale-v0",
            json={**payload, "client_message_id": "cmsg-2"},
            headers={"X-Session-Id": "sess-stream-1", "Idempotency-Key": "idem-stream-2"},
        )
        assert stale_res.status_code == 409
        assert stale_res.json()["code"] == "VERSION_CHANGED"

        # Cross-session L4 memory persistence & Turn-2 recall
        mem_res = client.get("/api/memories", headers={"X-Session-Id": "brand-new-session"})
        assert mem_res.status_code == 200
        mem_center = mem_res.json()
        assert len(mem_center["items"]) == 1
        mem_id = mem_center["items"][0]["memory_id"]
        assert "FDR-05" in mem_center["items"][0]["content"]

        # Turn 2 in brand-new session recalls the persisted L4 memory
        turn2_res = client.post(
            "/api/chat/stream",
            json={
                "session_id": "brand-new-session",
                "message": "6月15日12:45 FDR-05防雷措施建议",
                "client_message_id": "cmsg-turn2",
            },
            headers={"X-Session-Id": "brand-new-session", "Idempotency-Key": "idem-turn2"},
        )
        assert turn2_res.status_code == 200
        turn2_done = parse_sse_events(turn2_res.text)[-1][1]
        assert mem_id in (turn2_done.get("memories_used") or [])

        # Right-to-be-Forgotten via DELETE /api/memories/{memory_id}
        del_res = client.delete(
            f"/api/memories/{mem_id}",
            headers={"X-Session-Id": "brand-new-session"},
        )
        assert del_res.status_code == 200
        assert del_res.json()["memory_id"] == mem_id
        assert del_res.json()["deleted"] is True

        del_again = client.delete(
            f"/api/memories/{mem_id}",
            headers={"X-Session-Id": "brand-new-session"},
        )
        assert del_again.status_code == 200
        assert del_again.json()["deleted"] is False
        assert client.get("/api/memories", headers={"X-Session-Id": "brand-new-session"}).json()["items"] == []


def test_sse_midstream_disconnect_abandons_lease_with_zero_db_writes(tmp_path):
    store = AgentStore(tmp_path / "stream_disconnect.sqlite3")
    q = SimpleNamespace(mode="release", version="202606-v2")
    is_gone = {"value": False}
    cancelled = {"value": False}

    async def disconnected():
        return is_gone["value"]

    async def slow_agent_chat(q_arg, message, context, state, trace_id, deadline, *, emit=None, **kwargs):
        if emit:
            emit(
                {
                    "event": "agent_status",
                    "data": {
                        "agent": "forecast_risk",
                        "phase": "running",
                        "rationale": "评估FDR-05风险",
                    },
                }
            )
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled["value"] = True
            raise
        return {
            "chat": {
                "version": q_arg.version,
                "request_id": trace_id,
                "trace_id": trace_id,
                "planner": "llm",
                "status": "answered",
                "answer": "不应落盘",
                "plan": [],
                "steps": [],
                "sources": [],
                "report_id": None,
                "selection": None,
            },
            "steps": [],
            "evidence": [],
            "calls": [],
            "state": {"schema_version": 2, "context_version": q_arg.version},
            "memory_ops": [
                {
                    "kind": "preference",
                    "topic_key": "pref:table",
                    "content": "偏好表格输出",
                    "line_ids": [],
                    "importance": 4,
                }
            ],
            "episodes": [
                {
                    "turn_start": 1,
                    "turn_end": 1,
                    "time_anchor": "2026-06-15T12:45:00",
                    "line_ids": ["FDR-05"],
                    "summary_text": "不应落盘的摘要",
                }
            ],
        }

    async def run_scenario():
        received: list[tuple[str, dict]] = []
        gen = execute_stream(
            store,
            q,
            SimpleNamespace(chat=slow_agent_chat),
            session_id="sess-disc",
            payload={"message": "测试断连回滚", "client_message_id": "cm-disc"},
            request_id="req-disc-1",
            started=time.monotonic(),
            validate=validate_turn,
            key="key-disc-1",
            disconnected=disconnected,
        )
        async for chunk in gen:
            for ev_name, data in parse_sse_events(chunk):
                received.append((ev_name, data))
                if ev_name == "agent_status" and data.get("agent") == "forecast_risk":
                    is_gone["value"] = True
        return received

    seen = asyncio.run(run_scenario())
    assert any(ev == "agent_status" and d.get("agent") == "forecast_risk" for ev, d in seen)
    assert not any(ev in ("answer_chunk", "done") for ev, _ in seen)
    assert cancelled["value"] is True

    # Zero DB writes across messages, traces, memory_episodes, and memory_long_term, and session is unlocked
    with closing(sqlite3.connect(store.path)) as db:
        for table in ("traces", "messages", "memory_episodes", "memory_long_term"):
            assert db.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0
    retry_lease = store.reserve(
        "chat",
        "202606-v2",
        "req-disc-2",
        session_id="sess-disc",
        payload={"message": "测试断连回滚", "client_message_id": "cm-disc"},
        key="key-disc-1",
    )
    assert isinstance(retry_lease, Lease)
    store.abandon(retry_lease)


def test_memory_api_validation_operator_isolation_and_legacy_agent_compat(tmp_path, monkeypatch):
    make_llm_env(tmp_path, monkeypatch)
    agent, _ = build_scripted_agent()

    with TestClient(create_app()) as client:
        # Missing X-Session-Id on /api/memories is rejected with 422
        assert client.get("/api/memories").status_code == 422
        assert client.delete("/api/memories/any-id").status_code == 422

        # Rule-mode agent works on both /api/chat and /api/chat/stream without TypeError
        rule_stream = client.post(
            "/api/chat/stream",
            json={"session_id": "sess-rule", "message": "FDR-05 风险怎么样？"},
            headers={"X-Session-Id": "sess-rule"},
        )
        assert rule_stream.status_code == 200
        rule_events = parse_sse_events(rule_stream.text)
        assert [name for name, _ in rule_events][-2:] == ["answer_chunk", "done"]
        assert rule_events[-1][1]["status"] == "need_input"

        # Operator isolation via X-Operator-Id across sync POST /api/chat and GET /api/memories
        client.app.state.agent = agent
        client.app.state.planner = "llm"

        sync_alice = client.post(
            "/api/chat",
            json={
                "session_id": "sess-alice",
                "message": "记住我关注FDR-05，查6月15日12:45措施",
            },
            headers={"X-Session-Id": "sess-alice", "X-Operator-Id": "op-alice"},
        )
        assert sync_alice.status_code == 200
        assert sync_alice.json()["status"] == "answered"

        alice_mem = client.get(
            "/api/memories",
            headers={"X-Session-Id": "sess-check", "X-Operator-Id": "op-alice"},
        ).json()
        bob_mem = client.get(
            "/api/memories",
            headers={"X-Session-Id": "sess-check", "X-Operator-Id": "op-bob"},
        ).json()
        assert len(alice_mem["items"]) == 1
        assert bob_mem["items"] == []

        # Bob cannot delete Alice's memory
        alice_mid = alice_mem["items"][0]["memory_id"]
        wrong_del = client.delete(
            f"/api/memories/{alice_mid}",
            headers={"X-Session-Id": "sess-check", "X-Operator-Id": "op-bob"},
        ).json()
        assert wrong_del["deleted"] is False
        assert len(
            client.get(
                "/api/memories",
                headers={"X-Session-Id": "sess-check", "X-Operator-Id": "op-alice"},
            ).json()["items"]
        ) == 1

    # Also verify legacy positional-only/strict-signature chat callable works in execute()
    strict_store = AgentStore(tmp_path / "strict_sig.sqlite3")
    strict_q = SimpleNamespace(mode="release", version="202606-v2")

    async def strict_legacy_chat(q_arg, message, context, state, trace_id, deadline, max_iterations=6):
        return {
            "chat": {
                "version": q_arg.version,
                "request_id": trace_id,
                "trace_id": trace_id,
                "planner": "rule",
                "status": "need_input",
                "answer": "请补充时间",
                "plan": [],
                "steps": [],
                "sources": [],
                "report_id": None,
                "selection": None,
            },
            "steps": [],
            "evidence": [],
            "calls": [],
            "state": state,
        }

    strict_out = asyncio.run(
        execute(
            strict_store,
            strict_q,
            SimpleNamespace(chat=strict_legacy_chat),
            operation="chat",
            session_id="sess-strict",
            payload={"message": "测试无kwargs旧签名", "board_hint": T},
            request_id="req-strict",
            started=time.monotonic(),
            validate=validate_turn,
        )
    )
    assert strict_out["status"] == "need_input"


def test_sse_midstream_thunder_error_emits_error_event_and_abandons_lease(tmp_path):
    from thunder.exceptions import ThunderError

    store = AgentStore(tmp_path / "stream_err.sqlite3")
    q = SimpleNamespace(mode="release", version="202606-v2")

    async def failing_chat(q_arg, message, context, state, trace_id, deadline, *, emit=None, **kwargs):
        if emit:
            emit({"event": "agent_status", "data": {"agent": "orchestrator", "phase": "orchestrating"}})
        raise ThunderError("模型网关繁忙，请稍后重试。", code="UPSTREAM_BUSY", status_code=503)

    async def collect():
        chunks = [
            c
            async for c in execute_stream(
                store,
                q,
                SimpleNamespace(chat=failing_chat),
                session_id="sess-err",
                payload={"message": "测试流中错误", "client_message_id": "cm-err"},
                request_id="req-err-1",
                started=time.monotonic(),
                validate=validate_turn,
                key="key-err-1",
            )
        ]
        return parse_sse_events("".join(chunks))

    events = asyncio.run(collect())
    assert events[-1][0] == "error"
    assert events[-1][1]["code"] == "UPSTREAM_BUSY"
    assert events[-1][1]["retryable"] is True
    retry_lease = store.reserve(
        "chat",
        "202606-v2",
        "req-err-2",
        session_id="sess-err",
        payload={"message": "测试流中错误", "client_message_id": "cm-err"},
        key="key-err-1",
    )
    assert isinstance(retry_lease, Lease)
    store.abandon(retry_lease)


def test_post_reports_stream_five_sections_idempotency_cache_and_disconnect(tmp_path, monkeypatch):
    make_llm_env(tmp_path, monkeypatch)

    with TestClient(create_app()) as client:
        meta = client.get("/api/meta").json()
        assert "createReportStream" in meta["features"]

        body = {"time": "2026-06-15T12:52:00", "product": "near", "head": 1, "top_n": 5}
        headers = {
            "X-Session-Id": "sess-rep-stream",
            "Idempotency-Key": "idem-rep-1",
            "X-Operator-Id": "op-rep",
        }
        res = client.post(
            f"/api/reports/stream?expected_version={meta['version']}",
            json=body,
            headers=headers,
        )
        assert res.status_code == 200
        assert "text/event-stream" in res.headers["content-type"]

        events = parse_sse_events(res.text)
        ev_names = [name for name, _ in events]
        assert ev_names[0] == "report_meta"
        assert ev_names[-1] == "done"
        chunks = [data for name, data in events if name == "report_chunk"]
        assert [c["index"] for c in chunks] == [1, 2, 3, 4, 5]
        assert [c["section"] for c in chunks] == [
            "概况",
            "风险研判",
            "重点线路",
            "措施建议",
            "说明与溯源",
        ]
        done_report = events[-1][1]
        assert "".join(c["delta"] for c in chunks) == done_report["markdown"]

        # Idempotent replay with same Idempotency-Key returns full report_chunk + done
        replay_res = client.post(
            f"/api/reports/stream?expected_version={meta['version']}",
            json=body,
            headers=headers,
        )
        assert replay_res.status_code == 200
        replay_events = parse_sse_events(replay_res.text)
        assert [name for name, _ in replay_events] == ["report_chunk", "done"]
        assert replay_events[0][1]["delta"] == done_report["markdown"]
        assert replay_events[1][1] == done_report

        # Same session + different Idempotency-Key hits cached report, still streams 5 verbatim sections
        cached_res = client.post(
            "/api/reports/stream",
            json=body,
            headers={
                "X-Session-Id": "sess-rep-stream",
                "Idempotency-Key": "idem-rep-2",
                "X-Operator-Id": "op-rep",
            },
        )
        assert cached_res.status_code == 200
        cached_events = parse_sse_events(cached_res.text)
        cached_chunks = [data for name, data in cached_events if name == "report_chunk"]
        assert [c["index"] for c in cached_chunks] == [1, 2, 3, 4, 5]
        assert "".join(c["delta"] for c in cached_chunks) == done_report["markdown"]
        assert cached_events[-1][1]["report_id"] == done_report["report_id"]

        # Session directory lists the report-only session for op-rep
        sess_page = client.get("/api/sessions", headers={"X-Operator-Id": "op-rep"}).json()
        assert sess_page["total"] == 1
        assert sess_page["items"][0]["session_id"] == "sess-rep-stream"
        assert sess_page["items"][0]["report_count"] == 1
        assert sess_page["items"][0]["latest_report_id"] == done_report["report_id"]
        assert sess_page["items"][0]["title"] == "预警报告 2026-06-15 12:45"

    # Mid-stream disconnect on execute_report_stream rolls back lease with zero DB writes
    disc_store = AgentStore(tmp_path / "rep_disc.sqlite3")
    disc_q = SimpleNamespace(mode="release", version="202606-v2")
    gone = {"value": False}

    async def is_disconnected():
        return gone["value"]

    async def slow_prepare(q_arg, norm_params, trace_id, on_progress):
        on_progress(
            {
                "section": "概况",
                "index": 1,
                "total": 5,
                "delta": "# 雷电风险预警报告\n\n## 一、概况\n\n",
                "meta": {
                    "version": q_arg.version,
                    "model_version": "m1",
                    "frame_id": 1395,
                    "frame_time": "2026-06-15T12:45:00",
                    "product": "near",
                    "head": 1,
                    "top_n": 5,
                },
            }
        )
        await asyncio.sleep(10)
        return {}

    async def run_disc():
        seen: list[tuple[str, dict]] = []
        gen = execute_report_stream(
            disc_store,
            disc_q,
            object(),
            session_id="sess-rep-disc",
            payload={"time": "2026-06-15T12:45:00", "product": "near", "head": 1, "top_n": 5},
            request_id="req-rep-disc-1",
            started=time.monotonic(),
            validate=validate_turn,
            key="key-rep-disc",
            disconnected=is_disconnected,
            prepare_fn=slow_prepare,
        )
        async for raw in gen:
            for ev_name, data in parse_sse_events(raw):
                seen.append((ev_name, data))
                if ev_name == "report_chunk":
                    gone["value"] = True
        return seen

    seen_events = asyncio.run(run_disc())
    assert [name for name, _ in seen_events] == ["report_meta", "report_chunk"]
    with closing(sqlite3.connect(disc_store.path)) as raw_db:
        assert raw_db.execute("SELECT count(*) FROM reports").fetchone()[0] == 0
        assert raw_db.execute("SELECT count(*) FROM traces").fetchone()[0] == 0


def test_chat_stream_compile_warning_report_streams_report_chunks_live(tmp_path, monkeypatch):
    make_llm_env(tmp_path, monkeypatch)

    def report_handler(messages, tools):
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
                        "line_ids": [],
                        "tasks": [
                            {
                                "specialist": "action_report",
                                "rationale": "用户明确要求编制正式五段式雷电预警报告",
                                "goal": "编制2026-06-15T12:45:00的全域五段式雷电风险预警报告",
                            }
                        ],
                    },
                    ensure_ascii=False,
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
                            "args": {
                                "time": "2026-06-15T12:45:00",
                                "product": "near",
                                "head": 1,
                                "top_n": 5,
                            },
                        }
                    ],
                )
            return AIMessage(content="已完成五段式预警报告编制。")
        if "[ROLE:SYNTHESIZER]" in sys_text:
            return AIMessage(
                content=json.dumps(
                    {
                        "answer": "已为您编制 **2026-06-15 12:45** 全域五段式雷电风险预警报告，详情见右侧预览舱 [E1] [E4] [E5]。",
                        "memory_ops": [],
                        "suggestions": [],
                    },
                    ensure_ascii=False,
                )
            )
        raise AssertionError(f"Unexpected prompt: {sys_text[:120]}")

    report_agent = LightningAgent(planner=MultiAgentEngine(model=ScriptedMultiLLM(report_handler)))

    with TestClient(create_app()) as client:
        client.app.state.agent = report_agent
        client.app.state.planner = "llm"

        res = client.post(
            "/api/chat/stream",
            json={
                "session_id": "sess-chat-rep",
                "message": "请生成2026-06-15 12:45的雷电预警报告",
                "client_message_id": "cmsg-rep-1",
            },
            headers={"X-Session-Id": "sess-chat-rep", "Idempotency-Key": "idem-chat-rep-1"},
        )
        assert res.status_code == 200
        events = parse_sse_events(res.text)
        chunks = [data for name, data in events if name == "report_chunk"]
        assert [c["index"] for c in chunks] == [1, 2, 3, 4, 5]
        done_chat = events[-1][1]
        assert done_chat["status"] == "answered"
        assert done_chat["report_id"]

        saved_report = client.get(
            f"/api/reports/{done_chat['report_id']}",
            headers={"X-Session-Id": "sess-chat-rep"},
        ).json()
        assert "".join(c["delta"] for c in chunks) == saved_report["markdown"]

        sess_items = client.get("/api/sessions").json()["items"]
        assert sess_items[0]["session_id"] == "sess-chat-rep"
        assert sess_items[0]["turn_count"] == 1
        assert sess_items[0]["report_count"] == 1
        assert sess_items[0]["latest_report_id"] == done_chat["report_id"]

