"""Session isolation, idempotent retries and atomic publication on a local SQLite volume."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from thunder.exceptions import ThunderError


def dump(value) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def stamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def conflict(code: str, message: str) -> ThunderError:
    return ThunderError(message, code=code, status_code=409)


def missing() -> ThunderError:
    return ThunderError("未找到对应资源。", code="RESOURCE_NOT_FOUND", status_code=404)


def check_version(expected: str | None, actual: str) -> None:
    if expected is not None and expected != actual:
        raise conflict("VERSION_CHANGED", "数据已切版，请刷新后确认查询条件。")


@dataclass(frozen=True)
class Lease:
    request_id: str
    session_id: str
    version: str
    revision: int
    state: dict
    token: str
    operation: str


class AgentStore:
    """Each operation owns its connection. Never hold the writer lock over a tool call."""

    def __init__(self, path: Path, *, lease_seconds: float = 75):
        self.path = path
        self.lease_seconds = lease_seconds
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db:
            db.execute("PRAGMA journal_mode=WAL")
            current = db.execute("PRAGMA user_version").fetchone()[0]
            migrations = sorted(Path(__file__).with_name("migrations").glob("*.sql"))
            if not migrations or current > len(migrations):
                raise RuntimeError("数据库版本与程序不兼容。")
            if 0 < current < len(migrations):
                backup = path.with_suffix(f".{current}.{uuid4().hex}.sqlite3")
                with closing(sqlite3.connect(backup)) as dest:
                    db.backup(dest)
            for index, file in enumerate(migrations, 1):
                if int(file.stem) != index:
                    raise RuntimeError("数据库迁移序号不连续。")
                if index > current:
                    db.executescript("BEGIN IMMEDIATE;\n" + file.read_text("utf-8") + "\nCOMMIT;")
        with self._transaction() as db:
            self._reap(db)

    def _connect(self, deadline=None) -> sqlite3.Connection:
        timeout = 2 if deadline is None else min(2, max(0, deadline - time.monotonic()))
        db = sqlite3.connect(self.path, timeout=timeout, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        return db

    @contextmanager
    def _transaction(self, *, write=True, deadline=None) -> Iterator[sqlite3.Connection]:
        with closing(self._connect(deadline)) as db, db:
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db

    @staticmethod
    def _reap(db):
        # Expired requests cannot retain the session even when retried without a key.
        now = time.time()
        db.execute(
            """UPDATE sessions SET active_request_id=NULL WHERE active_request_id IN
                    (SELECT request_id FROM requests WHERE state='running' AND expires_at<=?)""",
            (now,),
        )
        db.execute(
            """UPDATE requests SET state='retryable',lease_token=NULL
                      WHERE state='running' AND expires_at<=?""",
            (now,),
        )

    def reserve(
        self,
        operation: str,
        version: str,
        request_id: str,
        *,
        session_id: str = "",
        payload: dict,
        key: str | None = None,
        expected: str | None = None,
    ) -> Lease | dict:
        """A completed response wins over a later change to the active version."""
        client = payload.get("client_message_id") if operation == "chat" else None
        scope = session_id if operation != "createSession" else ""
        digest = hashlib.sha256(dump([scope, operation, payload, expected]).encode()).hexdigest()
        token, created = uuid4().hex, stamp()
        with self._transaction() as db:
            self._reap(db)
            rows = db.execute(
                """SELECT * FROM requests WHERE scope=? AND operation=?
                      AND (idem_key=? OR client_message_id=?)""",
                (scope, operation, key, client),
            ).fetchall()
            if rows:
                previous = rows[0]
                if len(rows) != 1 or previous["payload_hash"] != digest:
                    raise conflict(
                        "IDEMPOTENCY_CONFLICT",
                        "该请求号已用于不同内容，请使用新的请求号。",
                    )
                if previous["state"] == "done":
                    return json.loads(previous["response_json"])
                if previous["state"] == "running":
                    raise conflict("REQUEST_IN_PROGRESS", "原请求仍在执行，请稍后用原请求号重试。")
                check_version(previous["source_version"], version)
                request_id = previous["request_id"]
            check_version(expected, version)
            if operation == "createSession":
                session_id = uuid4().hex
            db.execute(
                """INSERT OR IGNORE INTO sessions(session_id,context_version,created_at,updated_at)
                          VALUES(?,?,?,?)""",
                (session_id, version, created, created),
            )
            row = db.execute("SELECT * FROM sessions WHERE session_id=?", (session_id,)).fetchone()
            if row["active_request_id"]:
                raise conflict("SESSION_BUSY", "本会话还有正在执行的请求，请稍后重试。")
            expires = time.time() + self.lease_seconds
            if rows:
                db.execute(
                    """UPDATE requests SET state='running',lease_token=?,expires_at=?
                              WHERE request_id=?""",
                    (token, expires, request_id),
                )
            else:
                db.execute(
                    """INSERT INTO requests(request_id,scope,operation,idem_key,client_message_id,
                              payload_hash,source_version,state,lease_token,expires_at,created_at)
                              VALUES(?,?,?,?,?,?,?,'running',?,?,?)""",
                    (
                        request_id,
                        scope,
                        operation,
                        key,
                        client,
                        digest,
                        version,
                        token,
                        expires,
                        created,
                    ),
                )
            if operation == "createSession":
                response = {
                    "version": version,
                    "request_id": request_id,
                    "session_id": session_id,
                    "created_at": created,
                }
                self._complete(db, request_id, response)
                return response
            db.execute(
                "UPDATE sessions SET active_request_id=? WHERE session_id=?",
                (request_id, session_id),
            )
            state = json.loads(row["state_json"])
            if row["context_version"] != version:
                state = {
                    "confirmed": state.get("confirmed", {}),
                    "context_version": version,
                }
            return Lease(
                request_id,
                session_id,
                version,
                row["revision"],
                state,
                token,
                operation,
            )

    @staticmethod
    def _complete(db, request_id, response):
        db.execute(
            """UPDATE requests SET state='done',lease_token=NULL,expires_at=NULL,
                      http_status=200,response_json=? WHERE request_id=?""",
            (dump(response), request_id),
        )

    def abandon(self, lease: Lease):
        with self._transaction() as db:
            changed = db.execute(
                """UPDATE requests SET state='retryable',lease_token=NULL,expires_at=NULL
                         WHERE request_id=? AND state='running' AND lease_token=?""",
                (lease.request_id, lease.token),
            ).rowcount
            if changed:
                db.execute(
                    "UPDATE sessions SET active_request_id=NULL WHERE active_request_id=?",
                    (lease.request_id,),
                )

    @staticmethod
    def _assert_lease(db, lease: Lease, deadline: float):
        row = db.execute(
            """SELECT r.expires_at FROM requests r JOIN sessions s
                         ON s.active_request_id=r.request_id WHERE r.request_id=? AND r.lease_token=?
                         AND r.state='running' AND s.session_id=? AND s.revision=?""",
            (lease.request_id, lease.token, lease.session_id, lease.revision),
        ).fetchone()
        if not row or row["expires_at"] <= time.time():
            raise conflict("LEASE_EXPIRED", "原执行已失效，请重试。")
        if time.monotonic() >= deadline:
            raise ThunderError("本次处理超时，未提交。", code="TIMEOUT", status_code=503)

    def commit(
        self,
        lease: Lease,
        *,
        trace_id: str,
        result: dict,
        deadline: float,
        elapsed_ms: float,
        message: str | None = None,
        business_key: tuple | None = None,
    ) -> dict:
        """Publish a validated turn and its optional draft at one commit point."""
        sid = lease.session_id
        chat = result.get("chat")
        report = result.get("draft")
        created = stamp()
        records = [(trace_id, i, str(c.get("call_id", i)), dump(c)) for i, c in enumerate(result["calls"])]
        original = None
        with self._transaction(deadline=deadline) as db:
            self._assert_lease(db, lease, deadline)
            if report:
                if not business_key:
                    raise ValueError("缺少报告业务键")
                original = self._by_key(db, sid, business_key)
                if original:
                    report = original
                    if chat:
                        chat["report_id"] = original["report_id"]
                    else:
                        self._complete(db, lease.request_id, original)
                        db.execute(
                            "UPDATE sessions SET active_request_id=NULL WHERE session_id=?",
                            (sid,),
                        )
                        return original
            db.execute(
                """INSERT INTO traces VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    trace_id,
                    sid,
                    lease.request_id,
                    lease.version,
                    chat["planner"] if chat else None,
                    lease.operation,
                    chat["status"] if chat else "answered",
                    chat.get("iterations", 0) if chat else 0,
                    result.get("model_calls", 0),
                    elapsed_ms,
                    dump(result["steps"]),
                    created,
                ),
            )
            db.executemany("INSERT INTO tool_calls VALUES(?,?,?,?)", records)
            db.executemany(
                "INSERT INTO evidence VALUES(?,?,?,?)",
                [(trace_id, i, item["id"], dump(item)) for i, item in enumerate(result["evidence"])],
            )
            if report and not original:
                db.execute(
                    """INSERT INTO reports VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        report["report_id"],
                        sid,
                        dump(business_key),
                        lease.version,
                        report["frame_time"],
                        report["frame_id"],
                        report["product"],
                        report["head"],
                        report["model_version"],
                        business_key[5],
                        trace_id,
                        dump(report),
                        report["created_at"],
                    ),
                )
            if chat:
                db.execute(
                    "INSERT INTO messages VALUES(?,?,?,?,?,?,?)",
                    (
                        uuid4().hex,
                        sid,
                        lease.revision + 1,
                        message,
                        dump(chat),
                        trace_id,
                        created,
                    ),
                )
            self._assert_lease(db, lease, deadline)
            state = result["state"] if chat else lease.state
            db.execute(
                """UPDATE sessions SET revision=revision+1,context_version=?,state_json=?,
                       active_request_id=NULL,updated_at=? WHERE session_id=?""",
                (lease.version, dump(state), created, sid),
            )
            answer = chat or report
            self._complete(db, lease.request_id, answer)
            return answer

    @staticmethod
    def _by_key(db, sid, business_key):
        row = db.execute(
            "SELECT snapshot_json FROM reports WHERE session_id=? AND business_key=?",
            (sid, dump(business_key)),
        ).fetchone()
        return json.loads(row[0]) if row else None

    def report_for_key(self, sid, key):
        with self._transaction(write=False) as db:
            return self._by_key(db, sid, key)

    def report(self, sid: str, report_id: str):
        with self._transaction(write=False) as db:
            row = db.execute(
                "SELECT snapshot_json FROM reports WHERE session_id=? AND report_id=?",
                (sid, report_id),
            ).fetchone()
            if row is None:
                raise missing()
            return json.loads(row[0])

    def trace(self, sid: str, trace_id: str):
        with self._transaction(write=False) as db:
            row = db.execute(
                "SELECT * FROM traces WHERE session_id=? AND trace_id=?",
                (sid, trace_id),
            ).fetchone()
            if row is None:
                raise missing()
            items = db.execute(
                "SELECT record_json FROM evidence WHERE trace_id=? ORDER BY ordinal",
                (trace_id,),
            )
            return {
                "version": row["version"],
                "trace_id": trace_id,
                "status": row["status"],
                "steps": json.loads(row["steps_json"]),
                "evidence": [json.loads(v[0]) for v in items],
                "model_calls": row["model_calls"],
                "iterations": row["iterations"],
                "elapsed_ms": row["elapsed_ms"],
            }

    def calls(self, trace_id: str):
        """Internal evaluation API, never a public unscoped endpoint."""
        with self._transaction(write=False) as db:
            return [
                json.loads(v[0])
                for v in db.execute(
                    "SELECT record_json FROM tool_calls WHERE trace_id=? ORDER BY ordinal",
                    (trace_id,),
                )
            ]

    def page(self, sid: str, offset: int, limit: int, *, history: bool):
        table = "messages" if history else "reports"
        with self._transaction(write=False) as db:
            if history and not db.execute("SELECT 1 FROM sessions WHERE session_id=?", (sid,)).fetchone():
                raise missing()
            total = db.execute(f"SELECT count(*) FROM {table} WHERE session_id=?", (sid,)).fetchone()[0]
            if history:
                rows = db.execute(
                    """SELECT message_id,message,created_at,response_json FROM messages
                      WHERE session_id=? ORDER BY turn_no LIMIT ? OFFSET ?""",
                    (sid, limit, offset),
                )
                items = [
                    {
                        "message_id": r[0],
                        "message": r[1],
                        "created_at": r[2],
                        "response": json.loads(r[3]),
                    }
                    for r in rows
                ]
            else:
                rows = db.execute(
                    """SELECT report_id,version,created_at,frame_time,frame_id,product,head,
                        model_version FROM reports WHERE session_id=? ORDER BY created_at DESC,report_id DESC
                        LIMIT ? OFFSET ?""",
                    (sid, limit, offset),
                )
                items = [dict(r) for r in rows]
            end = offset + len(items)
            return {"items": items, "total": total, "next_offset": end if end < total else None}
