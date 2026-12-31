"""Operator-only release inspection, audit binding and switching. No HTTP writes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from uuid import uuid4

from thunder.application.queries import Queries
from thunder.data import read_json, write_atomic
from thunder.data.audit import bind_audit
from thunder.data.release import Paths, candidate
from thunder.exceptions import ThunderError

from .settings import configure


def main(argv=None):
    parser = argparse.ArgumentParser(description="检查并切换本机雷电教学数据版本。")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check")
    check.add_argument(
        "--require-predictions", action="store_true", help="缺少正式可用预测时返回非零，标签状态单独报告。"
    )
    commands.add_parser("status")
    activate = commands.add_parser("activate")
    activate.add_argument("--version", required=True)
    bind = commands.add_parser("bind-audit")
    bind.add_argument("--version", required=True)
    bind.add_argument("--source", required=True, type=Path)
    args = parser.parse_args(argv)
    configure()
    try:
        paths = Paths.environment()
        if args.command == "check":
            queries = Queries.load()
            try:
                health = queries.call("getHealth")
                ready = {c["name"] for c in health["components"] if c["status"] == "ready"}
                predictions_ready = queries.mode == "release" and "predictions" in ready
                report = {
                    "source": queries.mode,
                    "predictions_ready": predictions_ready,
                    "verification_ready": predictions_ready and "labels" in ready,
                    **health,
                }
                print(json.dumps(report, ensure_ascii=False))
                return int(
                    queries.mode == "unavailable" or args.require_predictions and not predictions_ready
                )
            finally:
                queries.close()
        if args.command == "status":
            active = paths.runtime / "active_release.json"
            pending = paths.runtime / "requested_release.json"
            status = read_json(active) if active.exists() else {}
            request = read_json(pending) if pending.exists() else {}
            print(json.dumps({"active": status, "requested": request}, ensure_ascii=False))
            return int(
                not status or bool(request and request.get("fingerprint") != status.get("fingerprint"))
            )
        snapshot = candidate(paths, args.version, full=args.command == "activate")
        try:
            if args.command == "bind-audit":
                bind_audit(paths, snapshot, args.source)
                print(f"{snapshot.version} 审计已绑定，重启或重新激活该版本后读取。")
            else:
                record = {
                    "version": snapshot.version,
                    "fingerprint": snapshot.fingerprint,
                    "request_id": uuid4().hex,
                }
                write_atomic(paths.runtime / "requested_release.json", record)
                print(f"已申请切换到 {snapshot.version}，请用 status 核对服务实际生效版本。")
            return 0
        finally:
            snapshot.close()
    except ThunderError as exc:
        print(f"{exc.code} {exc.message}")
    except (OSError, ValueError, KeyError):
        print("无法读取版本记录或写入运行目录，请检查文件及权限。")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
