"""Consistent online backup, including committed pages that are still in the WAL."""

import argparse
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from .settings import configure, db_path


def backup(source: Path, target: Path):
    if not source.is_file():
        raise FileNotFoundError("尚无会话库。")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb"):
        pass
    try:
        with (
            closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)) as db,
            closing(sqlite3.connect(target)) as output,
        ):
            db.backup(output)
            if (
                output.execute("PRAGMA integrity_check").fetchall() != [("ok",)]
                or output.execute("PRAGMA foreign_key_check").fetchone()
            ):
                raise RuntimeError("备份完整性检查失败。")
            if not output.execute("SELECT 1 FROM schema_migrations LIMIT 1").fetchone():
                raise RuntimeError("无法确认会话库版本。")
    except BaseException:
        target.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    configure()
    parser = argparse.ArgumentParser(description="在线备份会话及历史报告，拒绝覆盖已有备份。")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    source = db_path()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    target = args.out or source.parent / "backups" / f"agent-{stamp}.sqlite3"
    backup(source, target)
    print(target)
