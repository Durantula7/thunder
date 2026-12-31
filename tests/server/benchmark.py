"""Local loopback benchmark, isolated from operator data and chat history.

Run python -m tests.server.benchmark --source fixture (or csv, release).
No external LLM is contacted. Use the browser benchmark separately for paint times.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from socket import socket
from uuid import uuid4

import httpx
import psutil

from server import settings
from tests.server.fixtures import make_release


def sample(n, operation):
    elapsed = []
    for i in range(n):
        start = time.perf_counter()
        operation(i)
        elapsed.append(round((time.perf_counter() - start) * 1000, 2))
    ordered = sorted(elapsed)
    return {
        "n": n,
        "median_ms": ordered[(n - 1) // 2],
        "p95_ms": ordered[math.ceil(n * 0.95) - 1],
        "max_ms": max(ordered),
        "failures": 0,
    }


def rss_bytes(process):
    # Windows virtual environments can launch the interpreter as a child process.
    return sum(p.memory_info().rss for p in [process, *process.children(recursive=True)])


def benchmark(client, process, source, version):
    def meta(_):
        assert client.get("/api/meta").raise_for_status().json()["version"] == version

    def frame(i):
        t = datetime(2026, 6, 15 if i < 96 else 28) + timedelta(minutes=15 * (i % 96))
        item = (
            client.get(
                "/api/frame",
                params={
                    "time": t.isoformat(),
                    "head": 1,
                    "product": "near",
                    "points": 0,
                    "expected_version": version,
                },
            )
            .raise_for_status()
            .json()
        )
        assert item["frame_time"] == t.isoformat()
        if source == "fixture":
            assert item["forecast"] and len(item["lines"]["rank"]) == 10

    def ask(_):
        payload = {"session_id": uuid4().hex, "message": "查询6月15日11:45至12:45全域和FDR-05走廊实况落雷"}
        reply = client.post("/api/chat", json=payload).raise_for_status().json()
        assert reply["status"] == "answered" and reply["planner"] == "rule"

    def report(_):
        result = (
            client.post(
                "/api/reports",
                headers={"X-Session-Id": uuid4().hex},
                json={
                    "time": "2026-06-15T12:45:00",
                    "product": "near",
                    "head": 1,
                    "top_n": 5,
                },
            )
            .raise_for_status()
            .json()
        )
        assert len(result["evidence"]) == 5

    def rss():
        return round(rss_bytes(process) / 2**20, 1)

    ready_rss = rss()
    meta(0)
    frame(0)
    frame(96)
    ask(0)
    rows = {
        "source": source,
        "version": version,
        "ready_rss_mib": ready_rss,
        "two_days_rss_mib": rss(),
        "meta": sample(30, meta),
    }
    with ThreadPoolExecutor(max_workers=2) as pool:
        chat = pool.submit(sample, 30, ask)
        rows["frames"] = pool.submit(sample, 192, frame).result()
        rows["rule"] = chat.result()
    if source != "csv":
        report(0)
        rows["report"] = sample(30, report)
    return rows


def run(source):
    settings.configure()
    with tempfile.TemporaryDirectory() as tmp, socket() as sock:
        root = Path(tmp)
        env = dict(
            os.environ,
            PLANNER="rule",
            THUNDER_RESULTS_DIR=tmp,
            AGENT_DB_PATH=str(root / "runtime" / "bench.sqlite3"),
            THUNDER_ALLOW_FIXTURE=str(int(source == "fixture")),
            ALLOW_CSV_FALLBACK=str(int(source == "csv")),
        )
        if source != "release":
            env.update(THUNDER_ARTIFACTS_DIR=tmp, LIGHTNING_RELEASE="test-v1")
        if source == "fixture":
            make_release(root)
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()
        start = time.perf_counter()
        server = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "server.main:app",
                "--port",
                str(port),
                "--host",
                "127.0.0.1",
                "--no-access-log",
                "--log-level",
                "warning",
            ],
            env=env,
            cwd=settings.ROOT,
        )
        try:
            proc = psutil.Process(server.pid)
            peak = 0
            with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=20) as client:
                while server.poll() is None and time.perf_counter() - start < 180:
                    peak = max(peak, rss_bytes(proc))
                    try:
                        health = client.get("/api/health").raise_for_status().json()
                        break
                    except httpx.TransportError:
                        time.sleep(0.1)
                else:
                    raise RuntimeError("未能启动测试服务")
                startup = round((time.perf_counter() - start) * 1000, 1)
                peak = max(peak, rss_bytes(proc))
                if health["status"] == "unavailable":
                    raise RuntimeError("所选数据源不可用")
                rows = benchmark(client, proc, source, health["version"])
                return dict(
                    rows,
                    python=platform.python_version(),
                    platform=platform.platform(),
                    startup_ms=startup,
                    startup_sampled_peak_mib=round(peak / 2**20, 1),
                )
        finally:
            server.terminate()
            server.wait(timeout=15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="本机单进程 HTTP 测量，任一响应错误立即终止。")
    parser.add_argument("--source", choices=("fixture", "csv", "release"), required=True)
    print(json.dumps(run(parser.parse_args().source), ensure_ascii=False, indent=2))
