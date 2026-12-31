"""Measure a real CSV dashboard in fresh Chromium contexts with no HTTP mocks.

Set THUNDER_E2E_CSV and run python -m dashboard.tests.measure_service.
Only a temporary, private agent database is used. Prints JSON, no event details.
"""

from __future__ import annotations

import json
import math
import os
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

from .test_server_e2e import ROOT, application


def now_ms() -> float:
    return time.perf_counter() * 1000


def after_paint(page: Page) -> None:
    page.evaluate(
        "new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(()=>resolve())))"
    )


def wait_for_day(page: Page, started: float, strokes: str, pages: int) -> dict:
    # The board shows its KPI after all event pages and availability have arrived.
    # Roll renders all ten digits in its DOM. Only its accessible label is the actual value.
    page.locator(f'.k-number [aria-label="{strokes}"]').first.wait_for()
    page.locator(".geo canvas").first.wait_for()
    page.locator('[aria-label="时间轴"]:enabled').wait_for()
    after_paint(page)
    elapsed = round(now_ms() - started, 1)
    resources = page.evaluate("""() => {
        const requests = performance.getEntriesByType('resource')
            .filter(r=>new URL(r.name).pathname==='/api/observations/events')
        return {offsets:requests.map(r=>Number(new URL(r.name).searchParams.get('offset'))),
                transfer_ms:Math.round(requests.at(-1).responseEnd-requests[0].startTime)}
    }""")
    assert resources.pop("offsets") == [500 * i for i in range(pages)]
    return {"interactive_ms": elapsed, "pages": pages, **resources}


def select_full_day(page: Page, d: str, count: str, pages: int) -> dict:
    page.evaluate("performance.clearResourceTimings()")
    started = now_ms()
    page.get_by_label("回放日期").fill(d)
    return wait_for_day(page, started, count, pages)


def time_reconnects(page: Page, url: str) -> list[float]:
    page.goto(url + "/?live=1&start=20&speed=1&loop=0")
    page.wait_for_function(
        "Number(document.querySelector('[aria-label=时间轴]')?.value)>20 && document.querySelector('[aria-label=暂停]')"
    )
    samples = []
    for _ in range(10):
        after_paint(page)
        page.context.set_offline(True)
        page.locator(".summary").filter(has_text="断流").wait_for()
        slot = int(page.get_by_label("时间轴").input_value())
        started = now_ms()
        page.context.set_offline(False)
        page.wait_for_function(
            """s => Number(document.querySelector('[aria-label=时间轴]').value)>s
            && document.querySelector('.summary').textContent.includes('历史回放中')""",
            arg=slot,
        )
        after_paint(page)
        samples.append(round(now_ms() - started, 1))
        assert int(page.get_by_label("时间轴").input_value()) == slot + 1, (
            "non-contiguous replay"
        )
    return samples


def measure(page: Page, url: str) -> dict:
    started = now_ms()
    page.goto(url + "/")
    first = wait_for_day(page, started, "2,319", 25)
    page.click('a[href="#/history"]')
    page.get_by_label("起始时间").select_option("0")
    page.get_by_label("结束时间").select_option("96")
    page.locator('.k-number [aria-label="12,076"]').wait_for()
    cold = select_full_day(page, "2026-06-08", "102,347", 205)
    select_full_day(page, "2026-06-15", "12,076", 25)
    warm = select_full_day(page, "2026-06-08", "102,347", 205)
    assert "csv-" in page.locator(".releaseVersion").text_content()
    return {
        "first_screen": first,
        "june_08_first": cold,
        "june_08_repeat": warm,
        "reconnect_ms": time_reconnects(page, url),
    }


def main() -> None:
    csv = os.environ.get("THUNDER_E2E_CSV")
    if not csv:
        raise SystemExit("Set THUNDER_E2E_CSV to the local course CSV folder first.")
    runs = []
    with sync_playwright() as driver:
        for i in range(3):
            with (
                tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp,
                application(Path(tmp), csv_dir=csv) as server,
            ):
                browser = driver.chromium.launch()
                version = browser.version
                page = browser.new_page(
                    viewport={"width": 1366, "height": 768}, reduced_motion="reduce"
                )
                page.set_default_timeout(60000)
                runs.append(measure(page, server.url))
                browser.close()
                print(f"Completed run {i + 1}/3", file=sys.stderr, flush=True)
    times = sorted(t for run in runs for t in run["reconnect_ms"])
    summary = {
        key: statistics.median(run[key]["interactive_ms"] for run in runs)
        for key in ("first_screen", "june_08_first", "june_08_repeat")
    }
    print(
        json.dumps(
            {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "chromium": version,
                "assets": json.loads(
                    (ROOT / "dashboard/assets/version.json").read_text()
                ),
                "conditions": "CSV, Uvicorn 1 worker ready, localhost, fresh Chromium per run, 1366x768 reduced motion. System file cache retained.",
                "time_ms": "Browser action through correct KPI, visible canvas, enabled timeline and two animation frames. SSE from online through next visible consecutive frame at 1x.",
                "runs": runs,
                "interactive_median_ms": summary,
                "sse_recovery_ms": {
                    "n": len(times),
                    "median": statistics.median(times),
                    "p95": times[math.ceil(0.95 * len(times)) - 1],
                    "max": max(times),
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
