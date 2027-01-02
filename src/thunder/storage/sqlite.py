"""Session isolation, idempotent retries and atomic publication on a local SQLite volume."""

from __future__ import annotations

import hashlib
import json
import re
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


_CLAUSE_SPLIT_RE = re.compile(r"[。！？!?；;\n，,]+")


def _clean_whitespace(raw: str) -> str:
    return re.sub(r"\s+", " ", raw).strip()


def _derive_session_title(message: str) -> str:
    from thunder.agent.multi.memory import scrub_user_message

    cleaned = _clean_whitespace(scrub_user_message(message or "")).strip(" ，。！？；：、,.!?;:")
    if not cleaned:
        return "新研判会话"
    if len(cleaned) <= 22:
        return cleaned
    first_clause = _CLAUSE_SPLIT_RE.split(cleaned, maxsplit=1)[0].strip(" ，。！？；：、,.!?;:")
    if 6 <= len(first_clause) <= 22:
        return first_clause
    return cleaned[:21].rstrip() + "…"


def _derive_preview_text(message: str) -> str:
    from thunder.agent.multi.memory import scrub_user_message

    cleaned = _clean_whitespace(scrub_user_message(message or ""))
    if len(cleaned) <= 60:
        return cleaned
    return cleaned[:59].rstrip() + "…"


def _derive_report_title(report: dict) -> str:
    ft = str(report.get("frame_time") or "")[:16].replace("T", " ")
    return f"预警报告 {ft}".strip()[:22]


def _derive_report_preview(report: dict) -> str:
    ft = str(report.get("frame_time") or "")[:16].replace("T", " ")
    product = report.get("product") or ""
    head = report.get("head")
    suffix = f"（{product}/{head}）" if product and head is not None else ""
    return f"预警报告 {ft}{suffix}".strip()[:60]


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
        client = payload.get("client_message_id") if operation in ("chat", "chatStream") else None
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
                if "schema_version" not in state:
                    state = {
                        "confirmed": state.get("confirmed", {}),
                        "context_version": version,
                    }
                else:
                    anchors = dict(state.get("anchors") or {})
                    pending_neg = anchors.get("pending_negotiation")
                    if isinstance(pending_neg, dict) and pending_neg.get("version") not in (None, version):
                        anchors["pending_negotiation"] = None
                    state = {
                        "schema_version": state.get("schema_version", 2),
                        "context_version": version,
                        "confirmed": state.get("confirmed", {}),
                        "anchors": anchors,
                        "blackboard": {
                            "version": version,
                            "frame_id": None,
                            "focus_lines": [],
                            "top_ranked_lines": [],
                            "bottom_ranked_line": None,
                            "lines_by_level": {"red": [], "orange": [], "yellow": [], "blue": []},
                            "line_levels": {},
                            "hot_cells": [],
                            "last_report_id": None,
                        },
                        "dialogue_digest": state.get(
                            "dialogue_digest",
                            {"rolling_summary": "", "recent_turns": []},
                        ),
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
        principal_id: str = "default",
        episodes: list[dict] | None = None,
        memory_ops: list[dict] | None = None,
        recalled_memory_ids: list[str] | None = None,
    ) -> dict:
        """Publish a validated turn and its optional draft at one commit point."""
        from thunder.agent.multi.memory import scrub_user_message, validate_memory_ops

        sid = lease.session_id
        chat = result.get("chat")
        report = result.get("draft")
        created = stamp()
        records = [(trace_id, i, str(c.get("call_id", i)), dump(c)) for i, c in enumerate(result["calls"])]
        ep_list = episodes if episodes is not None else (result.get("episodes") or [])
        raw_ops = memory_ops if memory_ops is not None else (result.get("memory_ops") or [])
        safe_ops = validate_memory_ops(raw_ops) if raw_ops else []
        used_ids = recalled_memory_ids if recalled_memory_ids is not None else (
            (chat or {}).get("memories_used") or result.get("memories_used") or []
        )
        principal = (principal_id or "default").strip() or "default"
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
                            "UPDATE sessions SET active_request_id=NULL,deleted_at=NULL WHERE session_id=?",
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
            for ep in ep_list:
                if not isinstance(ep, dict):
                    continue
                summary_text = scrub_user_message(str(ep.get("summary_text") or "")).strip()
                if not summary_text:
                    continue
                ep_principal = (str(ep.get("principal_id") or principal)).strip() or "default"
                db.execute(
                    """INSERT INTO memory_episodes(
                           episode_id, principal_id, session_id, turn_start, turn_end,
                           data_version, time_anchor, line_ids_json, summary_text,
                           source_trace_id, created_at
                       ) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        str(ep.get("episode_id") or uuid4().hex),
                        ep_principal,
                        sid,
                        int(ep.get("turn_start", lease.revision + 1)),
                        int(ep.get("turn_end", lease.revision + 1)),
                        str(ep.get("data_version") or lease.version),
                        ep.get("time_anchor"),
                        dump(list(ep.get("line_ids") or [])),
                        summary_text,
                        trace_id,
                        str(ep.get("created_at") or created),
                    ),
                )
            for op in safe_ops:
                new_id = uuid4().hex
                existing = db.execute(
                    """SELECT memory_id FROM memory_long_term
                       WHERE principal_id=? AND kind=? AND topic_key=? AND status='active'""",
                    (principal, op["kind"], op["topic_key"]),
                ).fetchone()
                if existing:
                    db.execute(
                        "UPDATE memory_long_term SET status='superseded', updated_at=? WHERE memory_id=?",
                        (created, existing["memory_id"]),
                    )
                db.execute(
                    """INSERT INTO memory_long_term(
                           memory_id, principal_id, kind, topic_key, content, line_ids_json,
                           importance, status, superseded_by, source_session_id, source_trace_id,
                           hit_count, last_accessed_at, created_at, updated_at
                       ) VALUES (?,?,?,?,?,?,?,'active',NULL,?,?,0,NULL,?,?)""",
                    (
                        new_id,
                        principal,
                        op["kind"],
                        op["topic_key"],
                        op["content"],
                        dump(op["line_ids"]),
                        int(op["importance"]),
                        sid,
                        trace_id,
                        created,
                        created,
                    ),
                )
                if existing:
                    db.execute(
                        "UPDATE memory_long_term SET superseded_by=? WHERE memory_id=?",
                        (new_id, existing["memory_id"]),
                    )
            for mid in dict.fromkeys(str(x) for x in used_ids if x):
                db.execute(
                    """UPDATE memory_long_term
                       SET hit_count=hit_count+1, last_accessed_at=?
                       WHERE memory_id=? AND principal_id=? AND status='active'""",
                    (created, mid, principal),
                )
            self._assert_lease(db, lease, deadline)
            sess_row = db.execute(
                """SELECT title, preview_text, latest_report_id
                   FROM sessions WHERE session_id=?""",
                (sid,),
            ).fetchone()
            cur_title = (sess_row["title"] or "").strip() if sess_row else ""
            if not cur_title:
                if chat and message:
                    cur_title = _derive_session_title(message)
                elif report:
                    cur_title = _derive_report_title(report)
            if chat and message:
                new_preview = _derive_preview_text(message)
            elif report:
                new_preview = _derive_report_preview(report)
            else:
                new_preview = (sess_row["preview_text"] or "") if sess_row else ""
            new_turn_count = db.execute(
                "SELECT count(*) FROM messages WHERE session_id=?", (sid,)
            ).fetchone()[0]
            new_report_count = db.execute(
                "SELECT count(*) FROM reports WHERE session_id=?", (sid,)
            ).fetchone()[0]
            new_latest_report_id = (
                report["report_id"]
                if (report and report.get("report_id"))
                else (sess_row["latest_report_id"] if sess_row else None)
            )
            state = result["state"] if chat else lease.state
            db.execute(
                """UPDATE sessions
                   SET revision=revision+1,
                       context_version=?,
                       state_json=?,
                       active_request_id=NULL,
                       operator_id=?,
                       title=?,
                       preview_text=?,
                       turn_count=?,
                       report_count=?,
                       latest_report_id=?,
                       deleted_at=NULL,
                       updated_at=?
                   WHERE session_id=?""",
                (
                    lease.version,
                    dump(state),
                    principal,
                    cur_title,
                    new_preview,
                    new_turn_count,
                    new_report_count,
                    new_latest_report_id,
                    created,
                    sid,
                ),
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
            if history and not db.execute(
                "SELECT 1 FROM sessions WHERE session_id=? AND deleted_at IS NULL", (sid,)
            ).fetchone():
                raise missing()
            total = db.execute(f"SELECT count(*) FROM {table} WHERE session_id=?", (sid,)).fetchone()[0]
            if history:
                rows = db.execute(
                    """SELECT m.message_id, m.message, m.created_at, m.response_json, t.steps_json
                       FROM messages m
                       LEFT JOIN traces t ON m.session_id = t.session_id AND m.trace_id = t.trace_id
                       WHERE m.session_id=?
                       ORDER BY m.turn_no
                       LIMIT ? OFFSET ?""",
                    (sid, limit, offset),
                )
                items = []
                for r in rows:
                    turn_item = {
                        "message_id": r[0],
                        "message": r[1],
                        "created_at": r[2],
                        "response": json.loads(r[3]),
                    }
                    if r[4] is not None:
                        turn_item["trace_steps"] = json.loads(r[4])
                    items.append(turn_item)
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

    @staticmethod
    def _format_session_row(row: sqlite3.Row) -> dict:
        return {
            "session_id": row["session_id"],
            "title": row["title"],
            "preview_text": row["preview_text"],
            "turn_count": int(row["turn_count"]),
            "report_count": int(row["report_count"]),
            "latest_report_id": row["latest_report_id"],
            "pinned": bool(row["pinned"]),
            "context_version": row["context_version"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def list_sessions(
        self,
        principal_id: str = "default",
        *,
        q: str = "",
        offset: int = 0,
        limit: int = 50,
    ) -> dict:
        principal = (principal_id or "default").strip() or "default"
        needle = (q or "").strip()
        safe_offset = max(0, int(offset))
        safe_limit = max(1, min(200, int(limit)))
        where = (
            "operator_id=? AND deleted_at IS NULL AND (turn_count > 0 OR report_count > 0)"
        )
        params: list = [principal]
        if needle:
            where += (
                " AND INSTR(LOWER(title || ' ' || preview_text || ' ' || session_id), LOWER(?)) > 0"
            )
            params.append(needle)
        with self._transaction(write=False) as db:
            total = db.execute(
                f"SELECT count(*) FROM sessions WHERE {where}",
                params,
            ).fetchone()[0]
            rows = db.execute(
                f"""SELECT session_id, title, preview_text, turn_count, report_count,
                           latest_report_id, pinned, context_version, created_at, updated_at
                    FROM sessions
                    WHERE {where}
                    ORDER BY pinned DESC, updated_at DESC, session_id DESC
                    LIMIT ? OFFSET ?""",
                [*params, safe_limit, safe_offset],
            ).fetchall()
        items = [self._format_session_row(r) for r in rows]
        end = safe_offset + len(items)
        return {"items": items, "total": total, "next_offset": end if end < total else None}

    def update_session(
        self,
        session_id: str,
        principal_id: str = "default",
        *,
        title: str | None = None,
        pinned: bool | None = None,
    ) -> dict:
        principal = (principal_id or "default").strip() or "default"
        with self._transaction() as db:
            row = db.execute(
                """SELECT session_id, title, preview_text, turn_count, report_count,
                          latest_report_id, pinned, context_version, created_at, updated_at
                   FROM sessions
                   WHERE session_id=? AND operator_id=? AND deleted_at IS NULL""",
                (session_id, principal),
            ).fetchone()
            if row is None:
                raise missing()
            updates: list[str] = []
            values: list = []
            if title is not None:
                updates.append("title=?")
                values.append(_clean_whitespace(title)[:80])
            if pinned is not None:
                updates.append("pinned=?")
                values.append(1 if pinned else 0)
            if updates:
                db.execute(
                    f"UPDATE sessions SET {', '.join(updates)} WHERE session_id=? AND operator_id=?",
                    [*values, session_id, principal],
                )
                row = db.execute(
                    """SELECT session_id, title, preview_text, turn_count, report_count,
                              latest_report_id, pinned, context_version, created_at, updated_at
                       FROM sessions
                       WHERE session_id=? AND operator_id=? AND deleted_at IS NULL""",
                    (session_id, principal),
                ).fetchone()
            return self._format_session_row(row)

    def delete_session(self, session_id: str, principal_id: str = "default") -> dict:
        principal = (principal_id or "default").strip() or "default"
        now_iso = stamp()
        with self._transaction() as db:
            changed = db.execute(
                """UPDATE sessions
                   SET deleted_at=?
                   WHERE session_id=? AND operator_id=? AND deleted_at IS NULL""",
                (now_iso, session_id, principal),
            ).rowcount
        return {"session_id": session_id, "deleted": bool(changed > 0)}

    @staticmethod
    def _format_ltm_row(row: sqlite3.Row) -> dict:
        return {
            "memory_id": row["memory_id"],
            "kind": row["kind"],
            "topic_key": row["topic_key"],
            "content": row["content"],
            "line_ids": json.loads(row["line_ids_json"]),
            "importance": row["importance"],
            "updated_at": row["updated_at"],
        }

    @staticmethod
    def _format_episode_row(row: sqlite3.Row) -> dict:
        return {
            "episode_id": row["episode_id"],
            "session_id": row["session_id"],
            "turn_start": row["turn_start"],
            "turn_end": row["turn_end"],
            "data_version": row["data_version"],
            "time_anchor": row["time_anchor"],
            "line_ids": json.loads(row["line_ids_json"]),
            "summary_text": row["summary_text"],
            "created_at": row["created_at"],
        }

    def recall_memories(
        self,
        principal_id: str = "default",
        *,
        line_ids: list[str] | None = None,
        query_text: str = "",
        limit_ltm: int = 6,
        limit_episodes: int = 3,
    ) -> dict:
        """Relevance-gated recall of active L4 long-term memories and L3 episodic summaries (<=600 tokens)."""
        from thunder.agent.multi.memory import extract_line_ids

        principal = (principal_id or "default").strip() or "default"
        target_lines = set(line_ids or []) | set(extract_line_ids(query_text))
        tokens = [t for t in query_text.strip().split() if len(t) >= 2]
        char_budget = 1200
        used_chars = 0

        with self._transaction(write=False) as db:
            ltm_rows = db.execute(
                """SELECT memory_id, kind, topic_key, content, line_ids_json, importance, updated_at
                   FROM memory_long_term
                   WHERE principal_id=? AND status='active'
                   ORDER BY importance DESC, updated_at DESC
                   LIMIT 200""",
                (principal,),
            ).fetchall()
            ep_rows = db.execute(
                """SELECT episode_id, session_id, turn_start, turn_end, data_version,
                          time_anchor, line_ids_json, summary_text, created_at
                   FROM memory_episodes
                   WHERE principal_id=?
                   ORDER BY created_at DESC
                   LIMIT 100""",
                (principal,),
            ).fetchall()

        scored_ltm: list[tuple[float, str, dict]] = []
        for row in ltm_rows:
            item = self._format_ltm_row(row)
            row_lines = set(item["line_ids"])
            score = float(item["importance"]) * 2.0
            if item["kind"] == "watchlist":
                score += 2.5
            elif item["kind"] == "preference":
                score += 2.0
            if target_lines and row_lines:
                overlap = len(target_lines & row_lines)
                score += 10.0 * overlap if overlap else (-1.5 if item["kind"] == "domain_note" else 0.0)
            if tokens and any(tok in item["content"] or tok in item["topic_key"] for tok in tokens):
                score += 3.0
            scored_ltm.append((score, item["updated_at"], item))

        scored_ltm.sort(key=lambda x: (x[0], x[1]), reverse=True)
        selected_ltm: list[dict] = []
        for _, _, item in scored_ltm:
            if len(selected_ltm) >= max(0, limit_ltm):
                break
            cost = len(item["content"]) + len(item["topic_key"]) + 16
            if selected_ltm and used_chars + cost > char_budget:
                continue
            selected_ltm.append(item)
            used_chars += cost

        scored_eps: list[tuple[float, str, dict]] = []
        for idx, row in enumerate(ep_rows):
            ep = self._format_episode_row(row)
            ep_lines = set(ep["line_ids"])
            score = max(0.0, 2.0 - idx * 0.05)
            if target_lines and ep_lines:
                score += 10.0 * len(target_lines & ep_lines)
            if tokens and any(tok in ep["summary_text"] for tok in tokens):
                score += 3.0
            scored_eps.append((score, ep["created_at"], ep))

        scored_eps.sort(key=lambda x: (x[0], x[1]), reverse=True)
        selected_eps: list[dict] = []
        for _, _, ep in scored_eps:
            if len(selected_eps) >= max(0, limit_episodes):
                break
            cost = len(ep["summary_text"]) + 48
            if (selected_ltm or selected_eps) and used_chars + cost > char_budget:
                continue
            selected_eps.append(ep)
            used_chars += cost

        return {
            "principal_id": principal,
            "long_term": selected_ltm,
            "episodes": selected_eps,
        }

    def list_memories(self, principal_id: str = "default", *, limit: int = 50) -> dict:
        """List active L4 long-term memories and recent L3 episodic summaries for the Memory Center."""
        principal = (principal_id or "default").strip() or "default"
        cap = max(1, min(200, int(limit)))
        ep_cap = min(cap, 20)
        with self._transaction(write=False) as db:
            ltm_rows = db.execute(
                """SELECT memory_id, kind, topic_key, content, line_ids_json, importance, updated_at
                   FROM memory_long_term
                   WHERE principal_id=? AND status='active'
                   ORDER BY importance DESC, updated_at DESC
                   LIMIT ?""",
                (principal, cap),
            ).fetchall()
            ep_rows = db.execute(
                """SELECT episode_id, session_id, turn_start, turn_end, data_version,
                          time_anchor, line_ids_json, summary_text, created_at
                   FROM memory_episodes
                   WHERE principal_id=?
                   ORDER BY created_at DESC
                   LIMIT ?""",
                (principal, ep_cap),
            ).fetchall()
        return {
            "items": [self._format_ltm_row(r) for r in ltm_rows],
            "episodes": [self._format_episode_row(r) for r in ep_rows],
        }

    def delete_memory(self, memory_id: str, principal_id: str = "default") -> dict:
        """Soft-delete an active L4 memory item (Right-to-be-Forgotten)."""
        principal = (principal_id or "default").strip() or "default"
        now_iso = stamp()
        with self._transaction() as db:
            changed = db.execute(
                """UPDATE memory_long_term
                   SET status='deleted', updated_at=?
                   WHERE memory_id=? AND principal_id=? AND status='active'""",
                (now_iso, memory_id, principal),
            ).rowcount
        return {"memory_id": memory_id, "deleted": bool(changed > 0)}
