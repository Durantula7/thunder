"""FastAPI 对接路由契约、中文异常处理与 Provider 热插拔单元测试。"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.registry import register_agent_provider, reset_to_mocks
from thunder.schemas import AgentChatRequest, AgentChatResponse, RealtimeFrameEvent


@pytest.fixture(autouse=True)
def _reset_providers() -> None:
    reset_to_mocks()
    yield
    reset_to_mocks()


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app())


def test_health_meta_and_docs(client: TestClient) -> None:
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    health = r_health.json()
    assert health["ok"] is True
    assert health["is_mock"] is True
    assert "脱敏样本" in health["sample_statement"]

    r_meta = client.get("/api/meta")
    assert r_meta.status_code == 200
    meta = r_meta.json()
    assert meta["grid"]["rows"] == 65
    assert meta["grid"]["cols"] == 71
    assert len(meta["products"]) == 3
    assert len(meta["lines"]) == 10

    assert client.get("/docs").status_code == 200


def test_frame_route_and_chinese_validation_errors(client: TestClient) -> None:
    r_ok = client.get("/api/frames/1395", params={"product": "1h_3h", "head": 1})
    assert r_ok.status_code == 200
    data = r_ok.json()
    assert data["frame_time"] == "2026-06-15 12:45:00"
    assert len(data["prob_grid"]) == 65
    assert len(data["prob_grid"][0]) == 71
    assert len(data["line_risks"]) == 10

    # 越界帧号应返回结构化中文错误而非堆栈
    r_oob = client.get("/api/frames/9999")
    assert r_oob.status_code == 400
    err = r_oob.json()
    assert err["ok"] is False
    assert err["code"] == "VALIDATION_ERROR"
    assert "超出可预报范围" in err["message"]

    # 非法产品线
    r_bad_prod = client.get("/api/frames/1395", params={"product": "invalid_p"})
    assert r_bad_prod.status_code == 400
    assert r_bad_prod.json()["ok"] is False


def test_realtime_sse_stream_contract(client: TestClient) -> None:
    events: list[tuple[str, dict]] = []
    with client.stream(
        "GET",
        "/api/realtime/stream",
        params={"day": "2026-06-15", "speed": 200, "start": 50, "max_frames": 3},
    ) as resp:
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        current_event = ""
        for line in resp.iter_lines():
            if line.startswith("event: "):
                current_event = line.removeprefix("event: ").strip()
            elif line.startswith("data: "):
                payload = json.loads(line.removeprefix("data: "))
                events.append((current_event, payload))

    frame_events = [p for name, p in events if name == "frame"]
    complete_events = [p for name, p in events if name == "complete"]
    assert len(frame_events) == 3
    assert len(complete_events) == 1

    # 校验可完整反序列化为契约模型，且保留历史事件时间
    parsed = RealtimeFrameEvent.model_validate(frame_events[0])
    assert parsed.event_time.startswith("2026-06-15 ")
    assert parsed.frame_idx == 14 * 96 + 50
    assert frame_events[-1]["done"] is True


def test_agent_chat_and_hot_swap_provider(client: TestClient) -> None:
    # 默认 Mock：常规问句、拒答问句、追问问句
    r_normal = client.post("/api/agent/chat", json={"query": "2026-06-15 12:45 哪些线路需要重点值守？"})
    assert r_normal.status_code == 200
    assert r_normal.json()["status"] == "answered"

    r_refuse = client.post("/api/agent/chat", json={"query": "2026-06-16 下午带电作业风险如何？"})
    assert r_refuse.status_code == 200
    assert r_refuse.json()["status"] == "refused"

    r_clarify = client.post("/api/agent/chat", json={"query": "FDR-05 风险怎么样？"})
    assert r_clarify.status_code == 200
    assert r_clarify.json()["status"] == "need_clarification"

    # 空问句触发结构化中文错误
    r_empty = client.post("/api/agent/chat", json={"query": "   "})
    assert r_empty.status_code == 400
    assert r_empty.json()["ok"] is False

    # 验证 Provider 热插拔替换机制
    class CustomAgent:
        def is_llm_configured(self) -> bool:
            return True

        def chat(self, req: AgentChatRequest) -> AgentChatResponse:
            return AgentChatResponse(
                answer=f"CUSTOM:{req.query}",
                status="answered",
                iterations=2,
                planner_used="custom_test",
                is_mock=False,
            )

    register_agent_provider(CustomAgent())
    r_custom = client.post("/api/agent/chat", json={"query": "测试热插拔"})
    assert r_custom.status_code == 200
    body = r_custom.json()
    assert body["answer"] == "CUSTOM:测试热插拔"
    assert body["is_mock"] is False
    assert body["planner_used"] == "custom_test"
