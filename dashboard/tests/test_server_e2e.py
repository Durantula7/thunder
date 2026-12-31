"""Real Chromium + Uvicorn, with no route interception or user session writes.

The default test release is synthetic. Set THUNDER_E2E_CSV explicitly to also
exercise the course CSV and its independent reference counts.
"""

from __future__ import annotations

import json
import os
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
    page.locator(".answer pre").wait_for()
    original = page.locator(".answer pre").text_content()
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
    page.locator(".answer pre").wait_for()
    assert page.locator(".answer pre").text_content() == report["markdown"]
    page.get_by_text("查看报告证据与轨迹").click()
    expect(page.locator(".source-detail")).to_have_count(5)
    page.locator(".tool-step").first.wait_for()
    with page.expect_download() as download:
        page.get_by_text("保存报告").click()
    assert download.value.path().read_bytes() == report["markdown"].encode()
    page.reload()
    page.locator(".valid").wait_for()
    page.click(".ai")
    page.get_by_text("历史报告").click()
    expect(page.locator(".report-list")).to_contain_text("共 1 份")
    page.locator(".report-list>button").first.click()
    expect(page.locator(".answer pre")).to_have_text(report["markdown"])
    page.get_by_text("新会话").click()
    expect(page.get_by_text("历史报告")).to_have_count(0)
    expect(page.locator("article")).to_have_count(0)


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
    expect(page.locator("pre")).to_have_text(data["markdown"])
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
    expect(page.locator("pre")).to_have_text(first["markdown"])
    second = "test-v2" if first["version"] == "test-v1" else "test-v1"
    service.activate(second)
    with page.expect_response("**/api/reports?*") as clash:
        page.get_by_text("生成当前报告").click()
    assert clash.value.status == 409
    expect(page.locator(".releaseVersion")).to_have_text(second)
    expect(page.locator(".chat [role=alert]")).to_contain_text("数据已切版")
    page.get_by_text("历史报告").click()
    page.locator(".report-list>button").first.click()
    expect(page.locator("pre")).to_have_count(2)
    expect(page.locator("pre").last).to_have_text(first["markdown"])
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
