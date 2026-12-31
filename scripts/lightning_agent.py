"""M6 command line. Use --planner llm explicitly to contact a configured external service."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

if not __package__:
    sys.path[:0] = [
        str(Path(__file__).resolve().parents[1]),
        str(Path(__file__).resolve().parents[1] / "src"),
    ]

from thunder.agent.graph import LightningAgent, build_master_graph
from thunder.agent.planners import LLMPlanner, RulePlanner, preflight

__all__ = ["LLMPlanner", "LightningAgent", "RulePlanner", "build_master_graph"]


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="雷电研判。未提供 --message 时进入连续对话，/new 重置，/quit 退出。"
    )
    parser.add_argument(
        "--message", action="append", help="可重复使用，按提供顺序在同一会话提问"
    )
    parser.add_argument("--planner", choices=("rule", "llm"), default="rule")
    parser.add_argument("--eval", action="store_true", help="运行 M6 评测")
    parser.add_argument(
        "--probe",
        action="store_true",
        help="显式发起兼容性探测。会发送两次合成请求，可能产生计费。",
    )
    parser.add_argument("--suite", choices=("smoke", "release"), default="smoke")
    args = parser.parse_args(argv)
    if args.probe:
        if args.planner != "llm":
            parser.error("--probe 需显式选择 --planner llm")
        from server.settings import configure

        configure()
        result = asyncio.run(preflight())
        print(result.get("error", "中文、同轮双工具调用和错误回填探测通过。"))
        return 0 if result["ok"] else 2
    if args.eval:
        return import_module("scripts.06_eval_m6_agent").evaluate(
            args.planner, args.suite
        )
    with (
        TemporaryDirectory(prefix="thunder-cli-") as td,
        patch.dict(
            os.environ,
            {
                "PLANNER": args.planner,
                "AGENT_DB_PATH": str(Path(td) / "cli.sqlite3"),
                "THUNDER_RESULTS_DIR": td,
            },
        ),
    ):
        return dialogue(args)


def dialogue(args):
    from fastapi.testclient import TestClient

    from server.main import create_app

    with TestClient(create_app()) as client:
        meta = client.get("/api/meta").json()
        if meta.get("planner") != args.planner:
            print(
                "数据或规划器尚未就绪，请检查发布目录、课程数据与模型配置。",
                file=sys.stderr,
            )
            return 2
        print(
            f"数据版 {meta['version']}，规划模式 {meta['planner']}。命令行会话使用隔离临时库，退出后清除。"
        )
        session = uuid4().hex
        messages = iter(args.message or ())
        while True:
            try:
                line = next(messages) if args.message else input("提问 > ").strip()
            except (StopIteration, EOFError, KeyboardInterrupt):
                break
            if line == "/quit":
                break
            if line == "/new":
                session = uuid4().hex
                continue
            if not line:
                continue
            key = uuid4().hex
            result = client.post(
                "/api/chat",
                params={"expected_version": meta["version"]},
                headers={"Idempotency-Key": key},
                json={"session_id": session, "client_message_id": key, "message": line},
            )
            body = result.json()
            if result.status_code != 200:
                print(body["error"], file=sys.stderr)
                return 2
            print(body["answer"])
            print(f"状态 {body['status']}，轨迹 {body['trace_id']}。")
            if body.get("report_id"):
                report = client.get(
                    "/api/reports/" + body["report_id"],
                    headers={"X-Session-Id": session},
                )
                report.raise_for_status()
                print(report.json()["markdown"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
