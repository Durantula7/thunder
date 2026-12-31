"""Crashes, stale workers and SQL write faults at the commit boundary."""

import asyncio
import sqlite3
import time
from contextlib import closing
from types import SimpleNamespace

import pytest

from server.backup import backup
from thunder.application.turns import execute
from thunder.exceptions import ThunderError
from thunder.storage.sqlite import AgentStore, Lease


def take(store, key="same", number="first", **kwargs):
    return store.reserve(
        "chat", "v1", number, session_id="a", payload={"message": "question"}, key=key, **kwargs
    )


def commit(store, lease, **overrides):
    fields = {
        "trace_id": "trace1",
        "result": {
            "chat": {"status": "need_input", "planner": "rule", "request_id": lease.request_id},
            "state": {"confirmed": {"line_id": "FDR-05"}, "pending": {"old": 1}, "last_focus": {"old": True}},
            "calls": [{"call_id": "call-1"}],
            "evidence": [{"id": "T1"}],
            "steps": [],
        },
        "deadline": time.monotonic() + 5,
        "elapsed_ms": 1,
        "message": "question",
    }
    return store.commit(lease, **{**fields, **overrides})


def test_stale_workers_and_version(tmp_path):
    db = tmp_path / "agent.sqlite3"
    store = AgentStore(db, lease_seconds=-1)
    stale = take(store)
    fresh = AgentStore(db)
    valid = take(fresh, number="second")
    assert stale.token != valid.token and stale.request_id == valid.request_id
    with pytest.raises(ThunderError) as err:
        commit(store, stale)
    assert err.value.code == "LEASE_EXPIRED"
    store.abandon(stale)
    r = commit(fresh, valid)
    assert take(fresh, number="third") == r
    next_turn = fresh.reserve("chat", "v2", "fourth", session_id="a", payload={"message": "continue"})
    assert next_turn.state == {"confirmed": {"line_id": "FDR-05"}, "context_version": "v2"}
    fresh.abandon(next_turn)
    assert len(fresh.page("a", 0, 1, history=True)["items"]) == 1
    assert len(fresh.calls("trace1")) == 1


def test_crash_without_client_keys_and_clock_expiry(tmp_path):
    store = AgentStore(tmp_path / "agent.sqlite3", lease_seconds=-1)
    stale = take(store, key=None)
    store.lease_seconds = 5
    valid = take(store, key=None, number="second")
    assert valid.request_id != stale.request_id
    with pytest.raises(ThunderError) as err:
        commit(store, valid, deadline=time.monotonic() - 1)
    assert err.value.code == "TIMEOUT"
    store.abandon(valid)
    assert store.page("a", 0, 20, history=True)["total"] == 0


def test_rollback_when_response_cannot_be_saved(tmp_path):
    store = AgentStore(tmp_path / "agent.sqlite3")
    lease = take(store)
    with closing(sqlite3.connect(store.path)) as db:
        db.execute("""CREATE TRIGGER fail_last BEFORE UPDATE ON requests
                      WHEN NEW.state='done' BEGIN SELECT RAISE(FAIL,'test'); END""")
        with pytest.raises(sqlite3.IntegrityError):
            commit(store, lease)
        for table in ("traces", "messages", "tool_calls", "evidence", "reports"):
            assert db.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0
        assert db.execute("SELECT revision FROM sessions").fetchone()[0] == 0
        db.execute("DROP TRIGGER fail_last")
    store.abandon(lease)
    with pytest.raises(ThunderError) as conflict:
        store.reserve("chat", "v2", "retry", session_id="a", payload={"message": "question"}, key="same")
    assert conflict.value.code == "VERSION_CHANGED"
    retry = take(store, number="next")
    assert retry.request_id == lease.request_id
    commit(store, retry)


def test_disconnect_releases_session(tmp_path):
    store = AgentStore(tmp_path / "agent.sqlite3")
    q = SimpleNamespace(mode="fixture", version="v1")

    async def gone():
        return True

    async def work(*args, **kwargs):
        await asyncio.sleep(10)

    with pytest.raises(ThunderError) as error:
        asyncio.run(
            execute(
                store,
                q,
                SimpleNamespace(chat=work),
                operation="chat",
                session_id="a",
                payload={"message": "question"},
                request_id="one",
                started=time.monotonic(),
                key="same",
                validate=lambda *_: None,
                disconnected=gone,
            )
        )
    assert error.value.code == "DISCONNECTED"
    assert store.page("a", 0, 20, history=True)["total"] == 0
    assert isinstance(take(store, number="two"), Lease)


def test_busy_database_respects_deadline(tmp_path):
    store = AgentStore(tmp_path / "agent.sqlite3")
    lease = take(store)
    with closing(sqlite3.connect(store.path)) as other:
        other.execute("BEGIN IMMEDIATE")
        start = time.monotonic()
        with pytest.raises((sqlite3.OperationalError, ThunderError)):
            commit(store, lease, deadline=start + 0.075)
        assert time.monotonic() - start < 1.0
    store.abandon(lease)


def test_backup_with_live_wal(tmp_path):
    store = AgentStore(tmp_path / "current.sqlite3")
    copy = tmp_path / "backup.sqlite3"
    with closing(sqlite3.connect(store.path)) as reader:
        reader.execute("BEGIN")
        reader.execute("SELECT COUNT(*) FROM sessions")
        result = commit(store, take(store))
        backup(store.path, copy)
    with pytest.raises(FileExistsError):
        backup(store.path, copy)
    recovered = AgentStore(copy)
    assert take(recovered) == result
    assert recovered.page("a", 0, 100, history=True)["total"] == 1
