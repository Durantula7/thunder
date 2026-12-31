"""Use the same requests as the board. Nothing is mocked across HTTP, the graph or SQLite."""

import asyncio
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from server.main import create_app
from server.release import main as release
from tests.server.fixtures import make_release

ROOT = Path(__file__).resolve().parents[2]
T = {"time": "2026-06-15T12:52:00", "product": "near", "head": 1}
H = {"X-Session-Id": "test-a"}
OTHER = {"X-Session-Id": "test-b"}
R = dict(T, top_n=5)
W = {"start": "2026-06-15T11:45:00", "end": "2026-06-15T12:45:00"}
QUESTION = {
    "session_id": "test-a",
    "message": "结合起报前一小时实况研判这条线，并解释走廊格点依据。",
    "context": dict(T, line_id="FDR-05"),
    "client_message_id": "client-1",
}


@pytest.fixture
def env(tmp_path, monkeypatch):
    root = tmp_path / "artifacts"
    path = make_release(root)
    for key, value in {
        "LIGHTNING_RELEASE": path,
        "THUNDER_ARTIFACTS_DIR": root,
        "THUNDER_ALLOW_FIXTURE": 1,
        "THUNDER_RESULTS_DIR": tmp_path,
        "AGENT_DB_PATH": tmp_path / "db.sqlite3",
        "ALLOW_CSV_FALLBACK": "false",
        "PLANNER": "rule",
    }.items():
        monkeypatch.setenv(key, str(value))
    return root


@pytest.fixture
def http(env):
    with TestClient(create_app()) as client:
        yield client


def check(response, code=200):
    assert response.status_code == code, response.text[:450]
    result = response.json()
    assert result["request_id"]
    if code != 200:
        assert result["error"] and result["code"] and "Traceback" not in response.text
    return result


def test_openapi():
    spec = create_app().openapi()
    assert spec["info"]["version"] == "1.1.0"
    assert spec == json.loads((ROOT / "docs/contracts/openapi.json").read_text("utf8"))
    source = (ROOT / "dashboard/src/api.d.ts").read_text("utf8")
    operations = re.findall(r'  (\w+): \{method: "(\w+)"; url: "([^"]+)"; (.*?)ok: (\w+); error:', source)
    assert len(operations) == sum(map(len, spec["paths"].values())) == 32
    assert len(spec["paths"]) == 31
    for op, method, path, params, output in operations:
        definition = spec["paths"][path][method.lower()]
        assert definition["operationId"] == op
        required = {
            (loc, k): not optional
            for loc, group in re.findall(r"(path|query|header): \{(.*?)\}", params)
            for k, optional in re.findall(r'"([\w-]+)"(\??):', group)
        }
        actual = {(p["in"], p["name"]): p["required"] for p in definition.get("parameters", [])}
        if op == "chat":
            required["header", "X-Session-Id"] = False
        assert required == actual, op
        if method == "POST":
            ref = definition["requestBody"]["content"]["application/json"]["schema"]["$ref"]
            assert "body: " + ref.split("/")[-1] + ";" in params
        content = definition["responses"]["200"]["content"]
        if op == "replay":
            assert "text/event-stream" in content
        else:
            assert content["application/json"]["schema"]["$ref"].endswith("/" + output)


def test_reads(http):
    def get(path, params=None, code=200):
        return check(http.get("/api/" + path, params=params), code)

    meta = get("meta")
    v = meta["version"]
    assert meta["planner"] == "rule" and "chat" in meta["features"] and "createReport" in meta["features"]
    assert get("health")["features"] == meta["features"]
    assert (
        get("availability", {"date": "2026-06-15", "product": "near", "head": 1})["observation_frames"][-1]
        == 1439
    )
    assert get("capabilities")["planner"] == "rule"
    obs = get("observations", W)
    events = get("observations/events", dict(W, limit=2))
    assert events["total"] == obs["total_strokes"] and events["next_offset"] == 2
    item = events["items"][0]
    assert get("observations/events/" + item["event_id"])["event"] == item
    assert get("weather", dict(W, cell_id=2160))["items"][-1]["temp"] is None
    snapshot = get("frame", T)
    assert snapshot["forecast"]["frame_id"] == 1395
    assert snapshot["forecast"]["request_id"] == snapshot["request_id"] == snapshot["lines"]["request_id"]
    forecast = get("forecast", T)
    assert len(forecast["prob"]) == 4615 and forecast["prob"] == snapshot["forecast"]["prob"]
    assert get("forecast/grid", dict(T, line_id="FDR-05"))["cell_count"] == 6
    for product, heads in (("near", 2), ("h1x24", 24), ("h3x8", 8)):
        assert len(get("forecast/leads", {"time": T["time"], "product": product})["items"]) == heads
    assert get("forecast/verification", dict(T, threshold=0))["alarm_count"] == 4615
    assert get("forecast", T)["threshold"] == forecast["threshold"]
    assert len(get("lines", T)["rank"]) == 10
    detail = get("lines/FDR-05", T)
    assert len(detail["towers"]) == 295 and len(detail["corridor_cells"]) == 6
    assert get("lines/FDR-05/trend", dict(W, product="near", head=1))["items"]
    assert len(get("lines/FDR-05/faults")["items"]) == 2
    assert get("lines/analysis/sensitivity", T)["items"]
    assert get("replay/status")["version"] == v
    stream = http.get("/api/replay?start=95")
    assert "event: frame" in stream.text and "event: end" in stream.text and v in stream.text
    assert not any(
        i["measure_id"] == "M006" for i in get("measures", {"line_id": "FDR-01", "top_k": 18})["items"]
    )
    assert get("regulations/R004")["year"] == 2023
    for path in ("audit/quality", "models/metrics?product=near", "models/experiments"):
        check(http.get("/api/" + path), 503)
    assert get("capabilities", {"expected_version": "stale"}, 409)["current_version"] == v
    for path, query in [
        ("availability", {"date": "2026-06-15", "head": 0}),
        ("forecast", dict(T, head=-1)),
        ("forecast", dict(T, head=2)),
        ("forecast/grid", dict(T, threshold="nan")),
        ("observations/events", dict(W, limit=501)),
        ("observations", dict(W, cell_id=-1)),
        ("observations", dict(W, min_abs_ka="inf")),
        ("weather", W),
        ("lines", dict(T, extra="x")),
    ]:
        get(path, query, 422)
    for path in (
        "/local/test",
        "/src/main.ts",
        "/.env",
        "/results/metrics.json",
        "/api/api/replay",
        "/server/main.py",
    ):
        assert http.get(path).status_code == 404


def test_writes(http):
    key = {"Idempotency-Key": "123"}
    created = check(http.post("/api/sessions", json={}, headers=key))
    assert check(http.post("/api/sessions", json={}, headers=key)) == created
    check(http.post("/api/chat", json=QUESTION, headers=OTHER), 422)
    check(http.post("/api/chat", json=dict(QUESTION, message="  ")), 422)
    check(http.post("/api/chat", json=dict(QUESTION, context=dict(T, head=2))), 422)
    check(http.post("/api/chat?expected_version=stale", json=QUESTION), 409)
    path = "/api/sessions/test-a/messages"
    check(http.get(path, headers=H), 404)
    reply = check(http.post("/api/chat", json=QUESTION, headers=key))
    assert reply["status"] == "answered" and reply["selection"]["frame_id"] == 1395, reply
    assert check(http.post("/api/chat", json=QUESTION)) == reply
    assert (
        check(http.post("/api/chat", json=dict(QUESTION, message="新问题")), 409)["code"]
        == "IDEMPOTENCY_CONFLICT"
    )
    assert check(http.get(path, headers=H))["items"][0]["response"] == reply
    check(http.get(path, headers=OTHER), 404)
    check(http.get(path), 422)
    trace_path = "/api/traces/" + reply["trace_id"]
    trace = check(http.get(trace_path, headers=H))
    assert [s["tool"] for s in trace["steps"]] == [
        "query_lightning",
        "assess_line_risk",
        "query_grid_probability",
    ]
    check(http.get(trace_path, headers=OTHER), 404)
    check(http.post("/api/reports", json=R), 422)
    check(http.post("/api/reports", headers=H, json=dict(R, top_n=0)), 422)
    report = check(http.post("/api/reports", json=R, headers={**H, **key}))
    assert check(http.post("/api/reports", json=R, headers=H)) == report
    assert check(http.post("/api/reports", json=R, headers={**H, **key})) == report
    by_chat = check(
        http.post("/api/chat", json={"session_id": "test-a", "message": "生成这个时刻的报告", "context": T})
    )
    assert by_chat["report_id"] == report["report_id"], by_chat
    assert check(http.get("/api/reports", headers=H))["total"] == 1
    assert check(http.get("/api/reports", headers=OTHER))["total"] == 0
    assert check(http.get("/api/traces/" + report["trace_id"], headers=H))["model_calls"] == 0
    report_path = "/api/reports/" + report["report_id"]
    assert check(http.get(report_path, headers=H)) == report
    check(http.get(report_path, headers=OTHER), 404)
    assert check(http.post("/api/reports", json=R, headers=OTHER))["report_id"] != report["report_id"]
    assert check(http.get(path + "?limit=1&offset=1", headers=H))["next_offset"] is None


def test_concurrent_isolation(http, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    real = http.app.state.agent.chat

    async def wait(q, message, *args, **kwargs):
        if message == QUESTION["message"]:
            entered.set()
            await asyncio.to_thread(release.wait, 10)
        return await real(q, message, *args, **kwargs)

    monkeypatch.setattr(http.app.state.agent, "chat", wait)
    with ThreadPoolExecutor() as pool:
        pending = pool.submit(http.post, "/api/chat", json=QUESTION)
        try:
            assert entered.wait(4)
            assert check(http.post("/api/chat", json=QUESTION), 409)["code"] == "REQUEST_IN_PROGRESS"
            assert check(http.post("/api/reports", json=R, headers=H), 409)["code"] == "SESSION_BUSY"
            other = check(
                http.post("/api/chat", json={"message": "FDR-05 风险怎么样？", "session_id": "other"})
            )
            assert other["status"] == "need_input" and other["selection"] is None
        finally:
            release.set()
        assert check(pending.result()) == check(http.post("/api/chat", json=QUESTION))


def test_restart_and_version(env):
    key = {**H, "Idempotency-Key": "test"}
    with TestClient(create_app()) as client:
        v = check(client.get("/api/meta"))["version"]
        path = "/api/reports?expected_version=" + v
        report = check(client.post(path, json=R, headers=key))
        make_release(env, "test-v2")
        assert release(["activate", "--version", "test-v2"]) == 0
        deadline = time.monotonic() + 15
        while client.app.state.release_version == v and time.monotonic() < deadline:
            time.sleep(0.1)
        assert client.app.state.release_version == "test-v2"
    with TestClient(create_app()) as client:
        assert check(client.get("/api/meta"))["version"] != v
        assert check(client.post(path, json=R, headers=key)) == report
        check(client.post(path, json=R, headers=H), 409)
        assert check(client.get("/api/reports/" + report["report_id"], headers=H)) == report
        assert check(client.post("/api/reports", json=R, headers=H))["report_id"] != report["report_id"]


def test_components_fail_independently(env, monkeypatch):
    monkeypatch.setenv("PLANNER", "llm")
    monkeypatch.setenv("LIGHTNING_AGENT_MODEL", "unconfigured")
    monkeypatch.setenv("LIGHTNING_AGENT_API_KEY", "")
    with TestClient(create_app()) as client:
        meta = check(client.get("/api/meta"))
        assert meta["planner"] == "unavailable" and "chat" not in meta["features"]
        check(client.post("/api/chat", json=QUESTION), 503)
        check(client.post("/api/reports", json=R, headers=H))
    monkeypatch.setenv("AGENT_DB_PATH", str(env))
    with TestClient(create_app()) as client:
        assert "createReport" not in check(client.get("/api/meta"))["features"]
        check(client.post("/api/reports", json=R, headers=H), 503)
        check(client.get("/api/frame", params=T))


def test_legacy_adapter_isolated(env):
    from server.legacy_adapter import RealLightningAgentProvider
    from thunder.schemas import AgentChatRequest

    provider = RealLightningAgentProvider()
    try:
        first = provider.chat(AgentChatRequest(query="FDR-05 风险怎么样？", max_iterations=12))
        assert not first.is_mock and first.status == "need_clarification"
        other = provider.chat(AgentChatRequest(query="6月15日12:45", max_iterations=12))
        assert not other.referenced_lines and other.iterations <= 6
        result = provider.chat(AgentChatRequest(query="6月15日12:45 FDR-05 的风险？", max_iterations=1))
        assert result.iterations == 1 and result.status == "max_iterations"
    finally:
        provider.queries.close()


def test_blank_install_without_data_or_keys(tmp_path, monkeypatch):
    for key, value in {
        "THUNDER_ARTIFACTS_DIR": tmp_path / "empty",
        "LIGHTNING_RELEASE": "not-published",
        "THUNDER_RESULTS_DIR": tmp_path / "output",
        "THUNDER_RAW_DATA_DIR": tmp_path / "no-csv",
        "AGENT_DB_PATH": tmp_path / "blank.sqlite3",
        "ALLOW_CSV_FALLBACK": "true",
        "PLANNER": "rule",
    }.items():
        monkeypatch.setenv(key, str(value))
    with TestClient(create_app()) as client:
        health = check(client.get("/api/health"))
        assert health["status"] == "unavailable"
        meta = check(client.get("/api/meta"))
        assert not meta["products"] and not meta["replay_available"]
        assert not {"getFrame", "getForecast", "chat", "createReport"} & set(meta["features"])
        check(client.get("/api/frame", params=T), 503)
        check(client.post("/api/chat", json=QUESTION), 503)
        check(client.post("/api/reports", headers=H, json=R), 503)
        assert check(client.get("/api/reports", headers=H))["total"] == 0
