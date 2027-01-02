"""Real Chromium + Uvicorn, with no route interception or user session writes.

The default test release is synthetic. Set THUNDER_E2E_CSV explicitly to also
exercise the course CSV and its independent reference counts.
"""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from urllib.error import URLError
from urllib.parse import parse_qs, urlsplit
from urllib.request import urlopen

import numpy as np
import pytest
from playwright.sync_api import Page, expect, sync_playwright

from tests.server.fixtures import make_release

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Server:
    url: str
    env: dict[str, str]

    def activate(self, version: str):
        subprocess.run(
            [sys.executable, "-m", "server.release", "activate", "--version", version],
            cwd=ROOT,
            env=self.env,
            check=True,
            timeout=45,
        )
        for _ in range(100):
            with urlopen(self.url + "/api/meta", timeout=4) as response:
                if json.load(response)["version"] == version:
                    return
            time.sleep(0.1)
        pytest.fail("release activation did not change /api/meta")


@contextmanager
def application(root: Path, *, csv_dir: str | None = None):
    assert (ROOT / "dashboard/assets/board.js").exists(), (
        "Build dashboard assets before E2E"
    )
    results, artifacts = root / "results", root / "artifacts"
    results.mkdir()
    if not csv_dir:
        make_release(artifacts)
        make_release(artifacts, "test-v2")
    env = dict(os.environ)
    env.update(
        PLANNER="rule",
        LIGHTNING_RELEASE=str(artifacts / "test-v1"),
        THUNDER_ARTIFACTS_DIR=str(artifacts),
        THUNDER_RESULTS_DIR=str(results),
        THUNDER_RAW_DATA_DIR=csv_dir or str(root / "no-csv"),
        AGENT_DB_PATH=str(results / "runtime/agent.sqlite3"),
        THUNDER_ALLOW_FIXTURE="0" if csv_dir else "1",
        ALLOW_CSV_FALLBACK="true" if csv_dir else "false",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUTF8="1",
        PYTHONPATH=os.pathsep.join([str(ROOT / "src"), str(ROOT)]),
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = Server(f"http://127.0.0.1:{port}", env)
    with (root / "uvicorn.log").open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "server.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--no-access-log",
            ],
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            for _ in range(300):
                if proc.poll() is not None:
                    pytest.fail(
                        (root / "uvicorn.log").read_text(encoding="utf-8")[-2000:]
                    )
                try:
                    with urlopen(server.url + "/api/meta", timeout=2) as response:
                        version = json.load(response)["version"]
                    assert (
                        version.startswith("csv-") if csv_dir else version == "test-v1"
                    )
                    break
                except (URLError, TimeoutError):
                    time.sleep(0.1)
            else:
                pytest.fail("local service did not become ready")
            yield server
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


@pytest.fixture(scope="module")
def service(tmp_path_factory):
    with application(tmp_path_factory.mktemp("dashboard")) as server:
        yield server


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as playwright:
        instance = playwright.chromium.launch()
        yield instance
        instance.close()


@pytest.fixture
def page(browser):
    ctx = browser.new_context(
        viewport={"width": 1366, "height": 768}, reduced_motion="reduce"
    )
    view = ctx.new_page()
    errors = []
    view.on("pageerror", lambda error: errors.append(str(error)))
    view.set_default_timeout(12000)
    yield view
    ctx.close()
    assert not errors


def assert_report_preview_matches(page: Page, expected_markdown: str):
    expect(page.locator("article pre")).to_have_count(0)
    expect(page.locator("article .report-file-card").last).to_contain_text("雷电风险预警报告")
    wb = page.locator("aside.chat.workbench")
    expect(wb).to_have_class(re.compile(r"\breport-open\b"))
    pane = page.locator(".wb-report-pane")
    expect(pane).to_have_class(re.compile(r"\bis-open\b"))
    expect(pane.locator(".dossier-md")).to_contain_text("雷电风险预警报告")
    page.get_by_role("tab", name="Markdown 源码").click()
    expect(pane.locator("pre.report-source-pre")).to_have_text(expected_markdown)
    page.get_by_role("tab", name="公文排版").click()
    expect(pane.locator(".dossier-md")).to_be_visible()


def ask(page: Page, message: str):
    page.fill("textarea", message)
    with page.expect_response(
        lambda r: urlsplit(r.url).path == "/api/chat"
    ) as received:
        page.get_by_role("button", name="发送", exact=True).click()
    response = received.value
    assert response.ok, response.text()
    data = response.json()
    expect(page.locator("article").last.locator(".answer").first).to_contain_text(
        data["answer"][:15]
    )
    return data, response.request.post_data_json


def test_questions_navigation_and_evidence(page, service):
    page.goto(service.url + "/#/live")
    expect(page.locator(".lineSelected")).to_have_count(0)
    expect(page.locator(".rank-list .rname")).to_have_count(10)
    page.click(".ai")
    result, sent = ask(page, "FDR-05 风险怎么样？")
    assert "context" not in sent
    assert result["status"] == "need_input" and result["selection"] is None
    assert page.url.endswith("#/live")
    result, _ = ask(page, "6 月 28 日 12:52，未来三小时，结合前一小时实况。")
    assert result["selection"]["frame_time"] == "2026-06-28T12:45:00"
    expect(page.locator(".lineSelected")).to_contain_text("FDR-05")
    expect(page.locator(".day-picker")).to_contain_text("2026-06-28")
    assert page.url.endswith("#/forecast")
    last = page.locator("article").last
    last.get_by_text("查看工具与依据").click()
    steps = last.locator(".tool-step b")
    expect(steps).to_have_count(3)
    assert [
        text.split(". ")[1].split(" ")[0] for text in steps.all_text_contents()
    ] == [
        "query_lightning",
        "assess_line_risk",
        "query_grid_probability",
    ]
    # Compute independently from the unmodified fixture array, preserving all tower weights.
    array = np.load(
        Path(service.env["THUNDER_ARTIFACTS_DIR"])
        / result["version"]
        / "predictions/near/2026-06-28.npy",
        allow_pickle=False,
    )
    values = array[51, 1, 30, 30 + np.arange(295) % 6].astype(np.float64)
    score = f"{values.mean() * 1.08:.4f}"
    expect(page.locator(".rank-list .chosen b")).to_have_text(score)
    assert score in result["answer"]
    assert str(int((values >= 0.35).sum())) in result["answer"]
    rank, _ = ask(page, "跟其他线路比呢？")
    assert "FDR-05" in rank["answer"] and rank["selection"]["frame_id"] == 2643
    page.get_by_label("带入页面条件").check()
    result, sent = ask(page, "那 FDR-01 呢？")
    assert sent["context"] == {
        "time": "2026-06-28T12:45:00",
        "line_id": "FDR-05",
        "product": "near",
        "head": 1,
    }
    expect(page.locator(".lineSelected")).to_contain_text("FDR-01")
    # Re-applying the same line must keep it selected.
    page.get_by_text("定位到本次回答").last.click()
    expect(page.locator(".lineSelected")).to_contain_text("FDR-01")
    before = page.locator(".rank-list b").all_text_contents()
    expect(page.get_by_label("高斯平滑")).to_be_disabled()
    page.get_by_role("button", name="试算 35.0%").click()
    expect(page.locator(".verify")).to_contain_text("试算阈值")
    assert page.locator(".rank-list b").all_text_contents() == before
    page.get_by_label("重置试算").click()
    expect(page.locator(".verify")).to_contain_text("发布阈值")
    page.click(".ai")
    measures, _ = ask(page, "有什么防雷措施？依据在哪？")
    assert "M006" not in measures["answer"] and "M004" in measures["answer"]
    last.get_by_text("查看工具与依据").click()
    last.locator(".source-detail > summary").first.click()
    last.locator(".source-detail details > summary").filter(
        has_text="R004"
    ).first.click()
    expect(last.locator(".source-detail")).to_contain_text("测试主题")
    report, _ = ask(page, "生成这个时刻的预警报告。")
    assert report["report_id"] and report["selection"]["frame_id"] == 2643
    expect(page.locator("article pre")).to_have_count(0)
    expect(page.locator("article").last.locator(".report-file-card")).to_contain_text(
        "雷电风险预警报告"
    )
    expect(page.locator("aside.chat.workbench")).to_have_class(
        re.compile(r"\breport-open\b")
    )
    page.get_by_role("tab", name="Markdown 源码").click()
    page.locator(".wb-report-pane pre.report-source-pre").wait_for()
    original = page.locator(".wb-report-pane pre.report-source-pre").text_content()
    assert original and "# 雷电风险预警报告" in original
    page.get_by_role("tab", name="公文排版").click()
    with page.expect_response("**/api/reports?*") as button:
        page.get_by_text("生成当前报告").click()
    assert button.value.json()["markdown"] == original
    page.reload()
    page.locator(".valid").wait_for()
    page.click(".ai")
    page.get_by_text("查看本会话的历史问答").click()
    expect(page.locator("article")).to_have_count(6)
    page.get_by_text("新会话").click()
    result, after = ask(page, "这条线呢？")
    assert after["session_id"] != sent["session_id"] and "context" not in after
    assert result["selection"] is None
    expect(page.locator("article")).to_have_count(1)


def test_report_retry_export_history_and_reset(page, service):
    page.goto(service.url + "/#/forecast")
    page.locator(".valid").wait_for()
    page.click(".ai")
    page.get_by_label("报告重点线路条数").select_option("10")
    button = page.get_by_text("生成当前报告")
    # Genuine browser disconnect, no stubbed API response.
    page.context.set_offline(True)
    with page.expect_request("**/api/reports?*") as lost:
        button.click()
    retry = page.get_by_text("按原请求重试")
    retry.wait_for()
    page.context.set_offline(False)
    with page.expect_response("**/api/reports?*") as response:
        retry.click()
    report = response.value.json()
    repeated = response.value.request
    assert repeated.post_data == lost.value.post_data
    assert repeated.post_data_json["top_n"] == 10
    for header in ("idempotency-key", "x-session-id"):
        assert repeated.headers[header] == lost.value.headers[header]
    assert_report_preview_matches(page, report["markdown"])
    pane = page.locator(".wb-report-pane")
    pane.get_by_text("查看报告证据与轨迹").click()
    expect(pane.locator(".source-detail")).to_have_count(5)
    pane.locator(".tool-step").first.wait_for()
    with page.expect_download() as download:
        pane.get_by_role("button", name="保存报告").click()
    assert download.value.path().read_bytes() == report["markdown"].encode()
    page.reload()
    page.locator(".valid").wait_for()
    page.click(".ai")
    page.get_by_text("历史报告").click()
    expect(page.locator(".report-list")).to_contain_text("共 1 份")
    page.locator(".report-list .wb-report-dir-item").first.click()
    assert_report_preview_matches(page, report["markdown"])
    page.get_by_text("新会话").click()
    expect(page.get_by_text("历史报告")).to_have_count(0)
    expect(page.locator("article")).to_have_count(0)
    expect(page.locator("aside.chat.workbench")).not_to_have_class(
        re.compile(r"\breport-open\b")
    )


def test_history_filters_and_empty_forecast(page, service):
    page.goto(service.url + "/#/history")
    page.get_by_label("线路筛选").select_option("FDR-05")
    page.get_by_label("极性筛选").select_option("negative")
    page.click(".ai")
    page.get_by_label("带入页面条件").check()
    result, sent = ask(page, "风险怎么样？")
    assert sent["context"] == {"line_id": "FDR-05"}
    assert result["status"] == "need_input"
    expect(page.get_by_text("生成当前报告")).to_be_disabled()
    page.keyboard.press("Escape")
    page.click('a[href="#/forecast"]')
    page.get_by_label("回放日期").fill("2026-06-30")
    expect(page.locator(".day-picker")).to_contain_text("2026-06-30")
    expect(page.locator(".missing")).to_contain_text("暂无该时段预测")
    page.click(".ai")
    expect(page.get_by_text("生成当前报告")).to_be_disabled()


def test_playback_disconnect_and_report_from_answer(page, service):
    seen = []
    page.on(
        "request",
        lambda req: (
            seen.append(parse_qs(urlsplit(req.url).query))
            if urlsplit(req.url).path == "/api/replay"
            else None
        ),
    )
    page.goto(service.url + "/?live=1&start=50&speed=2&loop=0")
    page.wait_for_function(
        "Number(document.querySelector('[aria-label=时间轴]')?.value)>51"
    )
    page.context.set_offline(True)
    expect(page.locator(".summary")).to_contain_text("断流")
    last = int(page.get_by_label("时间轴").input_value())
    page.context.set_offline(False)
    page.wait_for_function(
        "last => Number(document.querySelector('[aria-label=时间轴]').value)>last",
        arg=last,
    )
    assert len(seen) > 1 and seen[-1]["start"] == ["50"]
    assert int(seen[-1]["after_id"][0]) > 0
    page.click(".ai")
    result, _ = ask(page, "6 月 28 日 12:45，FDR-05 未来三小时风险？")
    expect(page.locator(".day-picker")).to_contain_text("2026-06-15")
    assert result["selection"]["frame_time"].startswith("2026-06-28")
    with page.expect_response("**/api/reports?*") as response:
        page.get_by_text("按本次回答生成全域报告").click()
    data = response.value.json()
    assert data["frame_time"] == result["selection"]["frame_time"]
    assert_report_preview_matches(page, data["markdown"])
    page.get_by_text("定位到本次回答").click()
    expect(page.locator(".day-picker")).to_contain_text("2026-06-28")
    expect(page.locator(".lineSelected")).to_contain_text("FDR-05")
    expect(page.get_by_label("播放", exact=True)).to_be_visible()


def test_version_change_preserves_report_without_resubmission(page, service):
    page.goto(service.url + "/#/forecast")
    page.locator(".valid").wait_for()
    page.click(".ai")
    posted = []
    page.on("request", lambda req: posted.append(req) if req.method == "POST" else None)
    with page.expect_response("**/api/reports?*") as original:
        page.get_by_text("生成当前报告").click()
    first = original.value.json()
    assert_report_preview_matches(page, first["markdown"])
    second = "test-v2" if first["version"] == "test-v1" else "test-v1"
    service.activate(second)
    with page.expect_response("**/api/reports?*") as clash:
        page.get_by_text("生成当前报告").click()
    assert clash.value.status == 409
    expect(page.locator(".releaseVersion")).to_have_text(second)
    expect(page.locator(".chat [role=alert]")).to_contain_text("数据已切版")
    page.get_by_text("历史报告").click()
    page.locator(".report-list .wb-report-dir-item").first.click()
    expect(page.locator(".wb-report-pane .rp-badge-stale")).to_have_text("历史版本")
    assert_report_preview_matches(page, first["markdown"])
    assert len(posted) == 2


def test_sse_stops_on_release_switch_and_finishes_last_frame(page, service):
    page.goto(service.url + "/?live=1&start=50&speed=2&loop=1")
    page.wait_for_function(
        "Number(document.querySelector('[aria-label=时间轴]')?.value)>51"
    )
    old = page.locator(".releaseVersion").text_content()
    new = "test-v2" if old == "test-v1" else "test-v1"
    service.activate(new)
    expect(page.locator(".releaseVersion")).to_have_text(new, timeout=10000)
    expect(page.get_by_label("播放", exact=True)).to_be_enabled()
    expect(page.locator(".summary")).not_to_contain_text("断流")
    page.goto(service.url + "/?live=1&start=94&speed=4&loop=0")
    expect(page.locator(".summary")).to_contain_text("回放结束", timeout=10000)
    expect(page.get_by_label("时间轴")).to_have_value("95")
    expect(page.locator(".date strong")).to_have_text("23:45:00")
    expect(page.locator(".rank-list .rname")).to_have_count(10)


@pytest.mark.skipif(
    not os.getenv("THUNDER_E2E_CSV"), reason="course CSV directory not supplied"
)
def test_course_csv_reference_day(page, tmp_path):
    with application(tmp_path, csv_dir=os.environ["THUNDER_E2E_CSV"]) as server:
        page.goto(server.url + "/#/history")
        expect(page.locator('.k-number [aria-label="3,101"]')).to_be_visible(
            timeout=12000
        )
        page.get_by_label("线路筛选").select_option("FDR-05")
        expect(page.locator('.k-number [aria-label="13"]')).to_be_visible()
        page.get_by_label("极性筛选").select_option("negative")
        expect(page.locator('.k-number [aria-label="12"]')).to_be_visible()
        page.click(".ai")
        result, _ = ask(
            page, "6月15日12:45，起报前一小时全域和 FDR-05 走廊分别有多少次落雷？"
        )
        assert "3101" in result["answer"].replace(",", "") and "13" in result["answer"]
        assert result["selection"] is None
        expect(page.get_by_text("生成当前报告")).to_be_disabled()


_SCRIPTED_LLM_APP = '''from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager

from langchain_core.messages import AIMessage

from server.main import create_app
from server.runtime import lifespan as base_lifespan
from thunder.agent.graph import LightningAgent
from thunder.agent.multi.orchestrator import extract_json_dict
from thunder.agent.multi.supervisor_graph import MultiAgentEngine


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
        return await self.handler(messages, self.bound_tool_names)


async def _scripted_handler(messages, tools):
    sys_text = str(messages[0].content)
    human_blob = "\\n".join(str(m.content) for m in messages if m.type == "human")

    if "[ROLE:ORCHESTRATOR]" in sys_text:
        if "五段式雷电风险预警报告" in human_blob:
            return AIMessage(
                content="""```json
                {
                  "route": "dispatch",
                  "intent_label": "compile_formal_warning_report",
                  "time_anchor": "2026-06-28T12:45:00",
                  "product": "near",
                  "head": 1,
                  "line_ids": [],
                  "tasks": [
                    {
                      "specialist": "action_report",
                      "rationale": "用户明确请求编制 2026-06-28 12:45 全域正式五段式雷电风险预警报告，派发运维处置与报告智能体执行五段取证成文",
                      "goal": "编制 2026-06-28T12:45:00（near/1，前 8 条重点线路）五段式雷电风险预警报告"
                    }
                  ]
                }
                ```"""
            )
        if "走廊落雷实况" in human_blob:
            return AIMessage(
                content="""```json
                {
                  "route": "dispatch",
                  "intent_label": "corridor_lightning_observation",
                  "time_anchor": "2026-06-28T12:45:00",
                  "obs_window": ["2026-06-28T11:45:00", "2026-06-28T12:45:00"],
                  "product": "near",
                  "head": 1,
                  "line_ids": ["FDR-05"],
                  "tasks": [
                    {
                      "specialist": "obs_env",
                      "rationale": "用户核查起报前 1 小时 FDR-05 走廊落雷实况，派发实况与气象监测智能体检索事件库",
                      "goal": "查询 2026-06-28T11:45:00 至 2026-06-28T12:45:00 期间 FDR-05 走廊落雷次数与活跃格点"
                    }
                  ]
                }
                ```"""
            )
        return AIMessage(
            content="""```json
            {
              "route": "dispatch",
              "intent_label": "multi_line_mitigation_comparison",
              "time_anchor": "2026-06-28T12:45:00",
              "product": "near",
              "head": 1,
              "line_ids": ["FDR-05", "FDR-07"],
              "tasks": [
                {
                  "specialist": "action_report",
                  "rationale": "用户要求记住关注偏好并对比 FDR-05 与 FDR-07 风险与措施，由处置专家联动上游风险定级",
                  "goal": "协查 FDR-05 与 FDR-07 在 2026-06-28T12:45:00 的风险等级并匹配 10 kV 防雷措施"
                }
              ]
            }
            ```"""
        )

    if "[ROLE:SPECIALIST:obs_env]" in sys_text:
        if not any(m.type == "tool" for m in messages):
            await asyncio.sleep(0.14)
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "obs-e2e-1",
                        "name": "query_lightning_activity",
                        "args": {
                            "start_time": "2026-06-28T11:45:00",
                            "end_time": "2026-06-28T12:45:00",
                            "line_id": "FDR-05",
                        },
                    }
                ],
            )
        return AIMessage(content="已完成 FDR-05 走廊落雷实况统计。")

    if "[ROLE:SPECIALIST:action_report]" in sys_text:
        tool_count = sum(1 for m in messages if m.type == "tool")
        if "五段式雷电风险预警报告" in human_blob:
            if tool_count == 0:
                await asyncio.sleep(0.16)
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "rep-e2e-1",
                            "name": "compile_warning_report",
                            "args": {
                                "time": "2026-06-28T12:45:00",
                                "product": "near",
                                "head": 1,
                                "top_n": 8,
                            },
                        }
                    ],
                )
            return AIMessage(content="已完成全域五段式雷电风险预警报告编制与证据快照绑定。")
        if tool_count == 0:
            await asyncio.sleep(0.22)
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "peer-e2e-1",
                        "name": "consult_peer_specialist",
                        "args": {
                            "target_specialist": "forecast_risk",
                            "rationale": "共享账本尚无 FDR-05 与 FDR-07 在 12:45 的风险等级，需单向协查上游风险推演智能体",
                            "question": "批量评估 FDR-05 与 FDR-07 在 2026-06-28T12:45:00 的风险分与等级",
                            "line_ids": ["FDR-05", "FDR-07"],
                            "time": "2026-06-28T12:45:00",
                        },
                    }
                ],
            )
        if tool_count == 1:
            await asyncio.sleep(0.22)
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "meas-e2e-1",
                        "name": "lookup_measures_and_regulations",
                        "args": {"line_id": "FDR-05", "top_k": 1},
                    }
                ],
            )
        return AIMessage(content="已完成单向协查定级与 10 kV 防雷措施检索。")

    if "[ROLE:SPECIALIST:forecast_risk]" in sys_text:
        if not any(m.type == "tool" for m in messages):
            await asyncio.sleep(0.22)
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "risk-e2e-1",
                        "name": "assess_lines_risk",
                        "args": {
                            "line_ids": ["FDR-05", "FDR-07"],
                            "time": "2026-06-28T12:45:00",
                            "product": "near",
                            "head": 1,
                        },
                    }
                ],
            )
        return AIMessage(content="已返回 FDR-05 与 FDR-07 同帧风险对比证据。")

    if "[ROLE:SYNTHESIZER]" in sys_text:
        await asyncio.sleep(0.18)
        human_text = str(messages[-1].content)
        payload = extract_json_dict(human_text)
        ledger = payload.get("fact_ledger") or {}
        entries = ledger.get("entries") or []

        rep_entry = next(
            (e for e in entries if e.get("tool") == "compile_warning_report"), None
        )
        if rep_entry is not None:
            rep_data = rep_entry.get("data") or {}
            top_n_val = rep_data.get("top_n", 8)
            return AIMessage(
                content=json.dumps(
                    {
                        "answer": (
                            "## 全域雷电风险预警专报已生成\\n\\n"
                            f"已完成 `2026-06-28 12:45` 全域前 **{top_n_val}** 条重点线路五段式预警报告编制与证据核验 [E1]，"
                            "正式公文已在右侧独立报告预览舱展开，支持切换 **公文排版 / Markdown 源码** 及一键导出。"
                        ),
                        "memory_ops": [],
                        "suggestions": [
                            {
                                "label": "⚡ 核查 FDR-05 走廊落雷实况",
                                "message": "查询 2026-06-28 11:45 至 12:45 FDR-05 走廊落雷实况",
                                "attach_context": False,
                            }
                        ],
                    },
                    ensure_ascii=False,
                )
            )

        obs_entry = next(
            (e for e in entries if e.get("tool") == "query_lightning_activity"), None
        )
        if obs_entry is not None:
            obs_data = obs_entry.get("data") or {}
            strokes = obs_data.get("total_strokes", 0)
            active = obs_data.get("active_cells", 0)
            return AIMessage(
                content=json.dumps(
                    {
                        "answer": (
                            "## 走廊落雷实况核查结论\\n\\n"
                            f"经核查 `2026-06-28 11:45` 至 `2026-06-28 12:45` 期间，**FDR-05** 走廊共监测到入格落雷 **{strokes}** 次，"
                            f"涉及活跃格点 **{active}** 个 [E1]。"
                        ),
                        "memory_ops": [],
                        "suggestions": [
                            {
                                "label": "📄 生成同帧全域预警专报",
                                "message": "请编制 2026-06-28 12:45 全域五段式雷电风险预警报告",
                                "attach_context": False,
                            }
                        ],
                    },
                    ensure_ascii=False,
                )
            )
        risk_rows = []
        for entry in entries:
            if entry.get("tool") == "assess_lines_risk":
                risk_rows = entry.get("data", {}).get("items") or []
        valid_mids = ledger.get("valid_measure_ids") or []
        valid_rids = ledger.get("valid_regulation_ids") or []
        m_cite = f" [{valid_mids[0]}]" if valid_mids else ""
        r_cite = f" [{valid_rids[0]}]" if valid_rids else ""

        table_lines = [
            "## 多智能体协同研判结论",
            "",
            "已持久记住您对 **FDR-05**、**FDR-07** 的重点盯防清单与表格对比汇报偏好。基于 `2026-06-28 12:45`（`near/1`，未来 3 小时）单向协查核验结果如下：",
            "",
            "| 线路编号 | 展示风险分 | 核定等级 | 暴露杆塔 | 证据角标 |",
            "| :--- | ---: | :---: | ---: | :---: |",
        ]
        for row in risk_rows:
            lid = row["line_id"]
            score = f"{row['risk_score']:.4f}"
            lvl_cn = f"{row['risk_level_cn']}色"
            exp = f"{row['exposed_towers']} / {row['tower_count']}"
            table_lines.append(f"| **{lid}** | `{score}` | {lvl_cn} | {exp} | [E1] |")

        table_lines.extend(
            [
                "",
                "### 10 kV 防雷处置与规程依据",
                f"- 建议优先对高暴露走廊核查绝缘与防雷配置{m_cite}，关联技术标准索引见{r_cite} [E2]。",
            ]
        )
        return AIMessage(
            content=json.dumps(
                {
                    "answer": "\\n".join(table_lines),
                    "memory_ops": [
                        {
                            "kind": "watchlist",
                            "topic_key": "watchlist:primary_lines",
                            "content": "重点盯防线路 FDR-05 与 FDR-07",
                            "line_ids": ["FDR-05", "FDR-07"],
                            "importance": 5,
                        },
                        {
                            "kind": "preference",
                            "topic_key": "preference:report_format",
                            "content": "多线路研判优先采用 Markdown 对比表格呈现",
                            "line_ids": [],
                            "importance": 4,
                        },
                    ],
                    "suggestions": [
                        {
                            "label": "⚡ 查看 FDR-05 历史雷击故障",
                            "message": "查看 FDR-05 历史雷击故障档案明细",
                            "attach_context": False,
                        },
                        {
                            "label": "📈 查看连续多帧风险走势",
                            "message": "查看 FDR-05 在 2026-06-28 12:45 起的风险升降走势",
                            "attach_context": False,
                        },
                    ],
                },
                ensure_ascii=False,
            )
        )
    raise AssertionError(f"Unexpected role prompt: {sys_text[:100]}")


base_app = create_app()


@asynccontextmanager
async def _scripted_lifespan(a):
    async with base_lifespan(a):
        a.state.agent = LightningAgent(
            planner=MultiAgentEngine(model=ScriptedMultiLLM(_scripted_handler))
        )
        a.state.planner = "llm"
        yield


base_app.router.lifespan_context = _scripted_lifespan
app = base_app
'''


@contextmanager
def llm_application(root: Path):
    assert (ROOT / "dashboard/assets/board.js").exists(), (
        "Build dashboard assets before E2E"
    )
    results, artifacts = root / "results", root / "artifacts"
    results.mkdir()
    make_release(artifacts)
    (root / "scripted_llm_e2e_app.py").write_text(_SCRIPTED_LLM_APP, encoding="utf-8")

    env = dict(os.environ)
    env.update(
        PLANNER="rule",
        LIGHTNING_RELEASE=str(artifacts / "test-v1"),
        THUNDER_ARTIFACTS_DIR=str(artifacts),
        THUNDER_RESULTS_DIR=str(results),
        THUNDER_RAW_DATA_DIR=str(root / "no-csv"),
        AGENT_DB_PATH=str(results / "runtime/agent.sqlite3"),
        THUNDER_ALLOW_FIXTURE="1",
        ALLOW_CSV_FALLBACK="false",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUTF8="1",
        PYTHONPATH=os.pathsep.join([str(root), str(ROOT / "src"), str(ROOT)]),
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = Server(f"http://127.0.0.1:{port}", env)
    with (root / "uvicorn-llm.log").open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "scripted_llm_e2e_app:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--no-access-log",
            ],
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            for _ in range(300):
                if proc.poll() is not None:
                    pytest.fail(
                        (root / "uvicorn-llm.log").read_text(encoding="utf-8")[-2000:]
                    )
                try:
                    with urlopen(server.url + "/api/meta", timeout=2) as response:
                        meta = json.load(response)
                    assert meta["version"] == "test-v1" and meta["planner"] == "llm"
                    break
                except (URLError, TimeoutError):
                    time.sleep(0.1)
            else:
                pytest.fail("scripted llm service did not become ready")
            yield server
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def test_llm_sse_timeline_markdown_citations_and_memory_center(page, tmp_path):
    screenshot_dir = os.getenv("THUNDER_E2E_SCREENSHOT_DIR")
    out_dir = Path(screenshot_dir) if screenshot_dir else tmp_path
    out_dir.mkdir(parents=True, exist_ok=True)

    with llm_application(tmp_path) as server:
        page.goto(server.url + "/#/forecast")
        page.locator(".valid").wait_for()
        page.click(".ai")
        expect(page.locator(".chat")).to_contain_text("已连接模型与研判工具")
        mem_btn = page.get_by_role("button", name="记忆库")
        expect(mem_btn).to_be_visible()

        page.fill(
            "textarea",
            "请记住我重点盯防 FDR-05 和 FDR-07 且优先用表格汇报，对比 2026-06-28 12:45 两条线的风险与防雷措施",
        )
        page.get_by_role("button", name="发送", exact=True).click()

        # 1. Verify live SSE Multi-Agent collaboration bar and rationale appear in flight
        live_bar = page.locator(".chat .collab-live")
        expect(live_bar).to_be_visible()
        expect(live_bar).to_contain_text("调度理由")

        # 2. Wait for post-audit Markdown table, role badges, and clickable citation pills
        table = page.locator(".chat .md-table")
        expect(table).to_be_visible(timeout=12000)
        expect(live_bar).to_be_hidden()
        expect(table).to_contain_text("FDR-05")
        expect(table).to_contain_text("FDR-07")
        expect(page.locator(".chat .turn-badges")).to_contain_text("🤝 跨智能体单向协查")
        expect(page.locator(".chat .suggestion-chip")).to_have_count(2)

        # 3. Clicking [E1] pill auto-opens ToolEvidence and highlights E1 source-detail
        e1_pill = page.locator('.chat button.cite-pill[data-cite="E1"]').first
        expect(e1_pill).to_have_text("[E1]")
        e1_pill.click()
        highlighted = page.locator('.chat details.source-detail.is-highlighted[data-evidence-id="E1"]')
        expect(highlighted).to_be_visible()
        expect(page.locator(".chat details.evidence")).to_contain_text("assess_lines_risk")
        expect(page.locator(".chat details.evidence")).to_contain_text("理由：")

        shot_citations = out_dir / "m6_multi_agent_citations.png"
        page.screenshot(path=str(shot_citations))
        assert shot_citations.is_file() and shot_citations.stat().st_size > 0

        # 4. Open 🧠 记忆库 drawer, inspect persisted L4 memories, and exercise Right-to-be-Forgotten delete
        mem_btn.click()
        drawer = page.locator(".chat .memory-drawer")
        expect(drawer).to_be_visible()
        cards = drawer.locator(".memory-card")
        expect(cards).to_have_count(2)
        expect(drawer).to_contain_text("重点盯防线路 FDR-05 与 FDR-07")
        expect(drawer).to_contain_text("多线路研判优先采用 Markdown 对比表格呈现")

        shot_memory = out_dir / "m6_memory_center_drawer.png"
        page.screenshot(path=str(shot_memory))
        assert shot_memory.is_file() and shot_memory.stat().st_size > 0

        cards.filter(has_text="汇报偏好").get_by_role("button", name="遗忘").click()
        expect(cards).to_have_count(1)
        expect(drawer).not_to_contain_text("多线路研判优先采用 Markdown 对比表格呈现")
        expect(drawer).to_contain_text("重点盯防线路 FDR-05 与 FDR-07")

        # Start a brand-new session and confirm remaining L4 memory persists across sessions
        page.get_by_role("button", name="新会话").click()
        mem_btn.click()
        expect(drawer.locator(".memory-card")).to_have_count(1)
        expect(drawer).to_contain_text("重点盯防线路 FDR-05 与 FDR-07")


def test_research_workbench_3col_layout_thread_spine_sessions_and_streaming_reports(
    browser, tmp_path
):
    screenshot_dir = os.getenv("THUNDER_E2E_SCREENSHOT_DIR")
    out_dir = Path(screenshot_dir) if screenshot_dir else tmp_path
    out_dir.mkdir(parents=True, exist_ok=True)

    ctx = browser.new_context(
        viewport={"width": 1920, "height": 1080}, reduced_motion="reduce"
    )
    view = ctx.new_page()
    errors: list[str] = []
    view.on("pageerror", lambda error: errors.append(str(error)))
    view.set_default_timeout(15000)

    try:
        with llm_application(tmp_path) as server:
            view.goto(server.url + "/#/forecast")
            view.locator(".valid").wait_for()

            # 1. Layout & Collapsible Panels: 92px header stays visible above 1920x988 workbench,
            #    zero .shade backdrop, right ReportPreviewPane collapsed (0px) by default on entry!
            view.click("header .ai")
            wb = view.locator("aside.chat.workbench")
            expect(wb).to_be_visible()
            expect(view.locator("header .ai")).to_have_class(re.compile(r"\bactive\b"))
            expect(view.locator(".shade")).to_have_count(0)

            header_box = view.locator("header").bounding_box()
            wb_box = wb.bounding_box()
            assert header_box is not None and wb_box is not None
            assert abs(header_box["y"] - 0) <= 1 and abs(header_box["height"] - 92) <= 1.5
            assert (
                abs(wb_box["x"] - 0) <= 1
                and abs(wb_box["y"] - 92) <= 1.5
                and abs(wb_box["width"] - 1920) <= 2
                and abs(wb_box["height"] - 988) <= 2
            )

            sidebar = view.locator(".wb-sidebar")
            center = view.locator(".wb-center")
            report_pane = view.locator(".wb-report-pane")
            expect(wb).not_to_have_class(re.compile(r"\breport-open\b"))
            assert report_pane.bounding_box()["width"] == 0
            assert abs(sidebar.bounding_box()["width"] - 268) <= 2
            assert abs(center.bounding_box()["width"] - (1920 - 268)) <= 3

            # Left SessionSidebar collapses (268px -> 48px) and re-expands cleanly
            view.get_by_role("button", name="收起历史会话栏").click()
            expect(wb).to_have_class(re.compile(r"\bsidebar-collapsed\b"))
            assert abs(sidebar.bounding_box()["width"] - 48) <= 2
            assert abs(center.bounding_box()["width"] - (1920 - 48)) <= 3

            view.get_by_role("button", name="展开历史会话栏").click()
            expect(wb).not_to_have_class(re.compile(r"\bsidebar-collapsed\b"))
            assert abs(sidebar.bounding_box()["width"] - 268) <= 2

            # 2. Session 1 — Live Vertical THREAD Thinking Spine + Chat-Triggered Streaming Report
            view.fill(
                "textarea",
                "请记住我重点盯防 FDR-05 和 FDR-07 且优先用表格汇报，对比 2026-06-28 12:45 两条线的风险与防雷措施",
            )
            view.get_by_role("button", name="发送", exact=True).click()

            live_chain = view.locator(".thread-chain.is-live.collab-live")
            expect(live_chain).to_be_visible()
            expect(live_chain).to_contain_text("调度理由")

            turn1 = view.locator("article.thread-turn").first
            expect(turn1.locator(".md-table")).to_be_visible(timeout=12000)
            expect(live_chain).to_be_hidden()

            # Verify Gemini right/left dialogue geometry + smart-collapsed Thinking Card
            expect(turn1.locator(".thread-title")).to_have_count(0)
            expect(turn1.locator(".user-row .question")).to_contain_text("FDR-05")
            q1_box = turn1.locator(".user-row .question").bounding_box()
            a1_box = turn1.locator(".ai-row .answer").bounding_box()
            assert q1_box is not None and a1_box is not None and q1_box["x"] > a1_box["x"]

            # Completed Thinking Card defaults to collapsed (aria-expanded="false"); expand to verify internal nodes
            chain_toggle = turn1.locator(".thinking-toggle")
            expect(chain_toggle).to_have_attribute("aria-expanded", "false")
            expect(turn1.locator(".node-dataset")).to_have_count(0)
            chain_toggle.click()
            expect(chain_toggle).to_have_attribute("aria-expanded", "true")
            expect(turn1.locator(".node-plan")).to_contain_text("总控编排与时空消解")
            expect(turn1.locator(".node-dataset .using-eyebrow")).to_contain_text("Using")
            expect(turn1.locator(".node-dataset .dataset-card")).not_to_have_count(0)
            expect(turn1.locator(".node-dataset")).to_contain_text("predictions/near")
            expect(turn1.locator(".node-step.is-peer-fork")).to_contain_text("🤝 跨智能体单向协查")
            expect(turn1.locator(".node-step")).not_to_have_count(0)
            chain_toggle.click()
            expect(chain_toggle).to_have_attribute("aria-expanded", "false")
            expect(turn1.locator(".node-dataset")).to_have_count(0)

            # Right report pane remains collapsed when only non-report chat ran
            assert report_pane.bounding_box()["width"] == 0

            # Turn 2 in Session 1: Chat-triggered 5-section report streams directly into right pane!
            view.fill(
                "textarea",
                "请编制 2026-06-28 12:45 全域五段式雷电风险预警报告（前 8 条重点线路）",
            )
            view.get_by_role("button", name="发送", exact=True).click()

            turn2 = view.locator("article.thread-turn").nth(1)
            expect(turn2.locator(".report-file-card")).to_be_visible(timeout=12000)
            expect(turn2.locator(".answer")).to_contain_text("全域雷电风险预警专报已生成")
            q2_box = turn2.locator(".user-row .question").bounding_box()
            a2_box = turn2.locator(".ai-row .answer").bounding_box()
            assert q2_box is not None and a2_box is not None and q2_box["x"] > a2_box["x"]
            expect(view.locator("article pre")).to_have_count(0)

            # Right ReportPreviewPane auto-opened (~820px) with 5-section Dispatch Dossier
            expect(wb).to_have_class(re.compile(r"\breport-open\b"))
            assert abs(report_pane.bounding_box()["width"] - 820) <= 3
            dossier = report_pane.locator(".dossier-md")
            for heading in ("一、概况", "二、风险研判", "三、重点线路", "四、措施建议", "五、说明"):
                expect(dossier).to_contain_text(heading)
            expect(dossier.locator(".risk-pill.risk-red").first).to_be_visible()
            expect(dossier.locator(".risk-pill.risk-orange").first).to_be_visible()
            expect(dossier.locator(".risk-pill.risk-yellow").first).to_be_visible()
            for eid in ("E1", "E2", "E3", "E4", "E5"):
                expect(
                    dossier.locator(f'button.cite-pill[data-cite="{eid}"]').first
                ).to_be_visible()

            # Collapse right preview pane -> spacious width returned to middle dialogue
            view.get_by_role("button", name="收起预览舱").click()
            expect(wb).not_to_have_class(re.compile(r"\breport-open\b"))
            assert report_pane.bounding_box()["width"] == 0
            assert abs(center.bounding_box()["width"] - (1920 - 268)) <= 3

            # Capture Session 1 ID from active sidebar item
            expect(sidebar.locator(".wb-session-item.active")).to_have_count(1)
            s1_id = sidebar.locator(".wb-session-item.active").get_attribute("data-session-id")
            assert s1_id

            # 3. Create Session 2 (corridor lightning observation turn)
            sidebar.get_by_role("button", name="新建研判").click()
            expect(view.locator("article")).to_have_count(0)
            assert report_pane.bounding_box()["width"] == 0

            view.fill(
                "textarea",
                "查询 2026-06-28 11:45 至 12:45 FDR-05 走廊落雷实况",
            )
            view.get_by_role("button", name="发送", exact=True).click()
            expect(view.locator("article.thread-turn").first.locator(".answer")).to_contain_text(
                "走廊落雷实况核查结论", timeout=12000
            )
            s2_id = sidebar.locator(".wb-session-item.active").get_attribute("data-session-id")
            assert s2_id and s2_id != s1_id

            # 4. Create Session 3 & test direct POST /api/reports/stream button flow + tab toggle + .md download
            sidebar.get_by_role("button", name="新建研判").click()
            expect(view.locator("article")).to_have_count(0)
            view.get_by_label("报告重点线路条数").select_option("8")

            with view.expect_response(
                lambda r: urlsplit(r.url).path == "/api/reports/stream" and r.status == 200
            ) as stream_resp:
                view.get_by_role("button", name="生成当前报告").click()
            assert "text/event-stream" in (
                stream_resp.value.headers.get("content-type") or ""
            )

            expect(wb).to_have_class(re.compile(r"\breport-open\b"))
            assert abs(report_pane.bounding_box()["width"] - 820) <= 3
            expect(report_pane.locator(".dossier-md")).to_contain_text("五、说明", timeout=12000)
            expect(view.locator("article pre")).to_have_count(0)

            # Toggle [公文排版 | Markdown 源码] and download .md via 保存报告
            view.get_by_role("tab", name="Markdown 源码").click()
            streamed_md = report_pane.locator("pre.report-source-pre").text_content() or ""
            assert streamed_md.startswith("# 雷电风险预警报告") and "## 五、说明" in streamed_md
            view.get_by_role("tab", name="公文排版").click()

            with view.expect_download() as dl_info:
                report_pane.get_by_role("button", name="保存报告").click()
            assert dl_info.value.path().read_bytes() == streamed_md.encode("utf-8")

            s3_id = sidebar.locator(".wb-session-item.active").get_attribute("data-session-id")
            assert s3_id and s3_id not in (s1_id, s2_id)

            # Verify all 3 sessions appear in SessionSidebar (GET /api/sessions)
            expect(sidebar.locator(".wb-session-item")).to_have_count(3)

            # Delete Session 3 via DELETE /api/sessions/{id}
            s3_item = sidebar.locator(f'.wb-session-item[data-session-id="{s3_id}"]')
            s3_item.hover()
            with view.expect_response(
                lambda r: urlsplit(r.url).path == f"/api/sessions/{s3_id}"
                and r.request.method == "DELETE"
            ) as del_resp:
                s3_item.locator("button.is-danger").click()
            assert del_resp.value.ok
            expect(sidebar.locator(".wb-session-item")).to_have_count(2)

            # Rename & Pin Session 1 via PATCH /api/sessions/{id}
            s1_item = sidebar.locator(f'.wb-session-item[data-session-id="{s1_id}"]')
            s1_item.hover()
            s1_item.locator('button[aria-label^="重命名"]').click()
            rename_input = s1_item.locator(".wb-rename-input")
            rename_input.fill("FDR-05/07 重点走廊与预警专报")
            with view.expect_response(
                lambda r: urlsplit(r.url).path == f"/api/sessions/{s1_id}"
                and r.request.method == "PATCH"
            ) as patch_rename:
                rename_input.press("Enter")
            assert patch_rename.value.ok
            expect(s1_item).to_contain_text("FDR-05/07 重点走廊与预警专报")

            s1_item.hover()
            with view.expect_response(
                lambda r: urlsplit(r.url).path == f"/api/sessions/{s1_id}"
                and r.request.method == "PATCH"
            ) as patch_pin:
                s1_item.locator('button[aria-label^="置顶"]').click()
            assert patch_pin.value.ok
            expect(
                sidebar.locator(
                    f'[data-group="pinned"] .wb-session-item[data-session-id="{s1_id}"]'
                )
            ).to_have_count(1)

            # Switch back to Session 1 and verify full THREAD spine steps + report file card restore cleanly
            with view.expect_response(
                lambda r: urlsplit(r.url).path == f"/api/sessions/{s1_id}/messages"
            ) as hist_resp:
                s1_item.locator(".wb-session-select").click()
            assert hist_resp.value.ok

            expect(view.locator("article.thread-turn")).to_have_count(2)
            # Switching via .wb-session-select keeps right report pane collapsed by default!
            expect(wb).not_to_have_class(re.compile(r"\breport-open\b"))
            assert report_pane.bounding_box()["width"] == 0

            restored_t1 = view.locator("article.thread-turn").first
            restored_t2 = view.locator("article.thread-turn").nth(1)
            expect(restored_t1.locator(".thinking-toggle")).to_have_attribute(
                "aria-expanded", "false"
            )
            restored_t1.locator(".thinking-toggle").click()
            expect(restored_t1.locator(".thinking-toggle")).to_have_attribute(
                "aria-expanded", "true"
            )
            expect(restored_t1.locator(".node-dataset .using-eyebrow")).to_contain_text("Using")
            expect(restored_t1.locator(".node-step.is-peer-fork")).to_contain_text(
                "🤝 跨智能体单向协查"
            )
            expect(restored_t1.locator(".md-table")).to_contain_text("FDR-05")
            expect(restored_t2.locator(".report-file-card")).to_contain_text(
                "雷电风险预警报告"
            )

            # Ensure Turn 1 top is cleanly scrolled into view for Screenshot 1
            view.locator(".wb-thread-stage").evaluate("el => { el.scrollTop = 0 }")
            shot_default = out_dir / "workbench_thread_default.png"
            view.screenshot(path=str(shot_default))
            assert shot_default.is_file() and shot_default.stat().st_size > 0

            # Click detached Report File Card on Turn 2 to open full 3-column split view
            expect(restored_t2.locator(".thinking-toggle")).to_have_attribute(
                "aria-expanded", "false"
            )
            restored_t2.get_by_role("button", name="在右侧预览报告").click()
            expect(wb).to_have_class(re.compile(r"\breport-open\b"))
            assert abs(report_pane.bounding_box()["width"] - 820) <= 3
            expect(report_pane.locator(".dossier-md")).to_contain_text("三、重点线路")
            expect(
                report_pane.locator(".dossier-md .risk-pill.risk-red").first
            ).to_be_visible()
            restored_t2.locator(".report-file-card").scroll_into_view_if_needed()
            report_pane.locator(".rp-canvas-scroll").evaluate("el => { el.scrollTop = 0 }")

            shot_split = out_dir / "workbench_split_report_preview.png"
            view.screenshot(path=str(shot_split))
            assert shot_split.is_file() and shot_split.stat().st_size > 0

            # Collapse left sidebar to 48px icon rail while keeping dialogue + right report previewer open
            view.get_by_role("button", name="收起历史会话栏").click()
            expect(wb).to_have_class(re.compile(r"\bsidebar-collapsed\b"))
            assert abs(sidebar.bounding_box()["width"] - 48) <= 2
            assert abs(report_pane.bounding_box()["width"] - 820) <= 3
            report_pane.locator(".rp-canvas-scroll").evaluate("el => { el.scrollTop = 340 }")

            shot_collapsed = out_dir / "workbench_collapsed_rail_report.png"
            view.screenshot(path=str(shot_collapsed))
            assert shot_collapsed.is_file() and shot_collapsed.stat().st_size > 0

            # Re-expand left sidebar cleanly
            view.get_by_role("button", name="展开历史会话栏").click()
            assert abs(sidebar.bounding_box()["width"] - 268) <= 2
    finally:
        ctx.close()
    assert not errors
