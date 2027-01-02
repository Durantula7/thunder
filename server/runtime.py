"""One active release per worker. A request keeps a strong reference until completion."""

from __future__ import annotations

import asyncio
import logging
import sqlite3
import threading
from contextlib import asynccontextmanager, suppress

from thunder.exceptions import DataNotReadyError, ThunderError
from thunder.storage.sqlite import AgentStore

from . import settings

log = logging.getLogger("uvicorn.error")
HISTORY = (
    "createSession",
    "listSessions",
    "updateSession",
    "deleteSession",
    "listMessages",
    "getTrace",
    "listReports",
    "getReport",
    "listMemories",
    "deleteMemory",
)
REPLAY = ("replay", "getReplayStatus")
_LIGHTWEIGHT_OPS = frozenset(
    {
        "getHealth",
        "getMeta",
        "getCapabilities",
        "getAvailability",
        "getLineFaults",
        "findMeasures",
        "getRegulation",
        "getQuality",
        "getMetrics",
        "listExperiments",
    }
)


def busy():
    return ThunderError("当前查询较多，请稍后重试。", code="BUSY", status_code=429)


def database(state) -> AgentStore:
    if state.store is None:
        raise DataNotReadyError("会话存储不可用，数据查询仍可使用。")
    return state.store


class BoundQueries:
    """Read-only access for HTTP and tools, including this session's cached reports."""

    def __init__(self, state, queries, request_id, session_id=None):
        self._queries = queries
        self._request_id = request_id
        self._session = session_id
        self._slots = state.query_slots
        self._store = state.store
        self.version = queries.version
        self.mode = queries.mode
        self.planner = state.planner if self._store and self.mode != "unavailable" else "unavailable"
        self.features = [*queries.features]
        if self.mode != "unavailable":
            self.features.extend(REPLAY)
        if self._store:
            self.features.extend(HISTORY)
            if self.planner != "unavailable":
                self.features.extend(("chat", "chatStream"))
            if state.reporter and "getForecast" in self.features:
                self.features.extend(("createReport", "createReportStream"))
        self.features = sorted(set(self.features))

    def report_for_key(self, key):
        return self._store.report_for_key(self._session, key) if self._store and self._session else None

    def call(self, operation, **kwargs):
        use_slot = operation not in _LIGHTWEIGHT_OPS
        if use_slot and not self._slots.acquire(blocking=False):
            raise busy()
        try:
            data = self._queries.call(operation, **{**kwargs, "request_id": self._request_id})
        finally:
            if use_slot:
                self._slots.release()
        if operation == "getMeta":
            return dict(
                data,
                planner=self.planner,
                features=self.features,
                replay_available=self.mode != "unavailable",
            )
        if operation == "getCapabilities":
            return dict(data, planner=self.planner)
        if operation == "getHealth":
            components = list(data["components"])
            for name, ready, detail in (
                ("storage", bool(self._store), "历史记录与写请求不可用"),
                ("planner", self.planner != "unavailable", "问答不可用，请检查配置或数据"),
                ("dashboard", (settings.BOARD / "assets/version.json").is_file(), "请构建大屏"),
            ):
                components.append(
                    {
                        "name": name,
                        "status": "ready" if ready else "missing",
                        "detail": "就绪" if ready else detail,
                    }
                )
            status = data["status"]
            if status == "ready" and any(c["status"] == "missing" for c in components):
                status = "degraded"
            return dict(data, status=status, features=self.features, components=components)
        return data


def install(state, candidate):
    state.queries = candidate
    state.release_version = candidate.version


async def poll(state):
    while True:
        await asyncio.sleep(1)
        try:
            candidate = await asyncio.to_thread(state.queries.poll)
            if candidate is not None:
                await asyncio.to_thread(candidate.mark_active)
                install(state, candidate)
        except (OSError, ThunderError, ValueError, KeyError) as exc:
            log.warning("保留当前数据版本，切换失败 (%s)", type(exc).__name__)


def create_agents(state):
    from thunder.agent.graph import LightningAgent

    state.reporter = LightningAgent(planner="rule")
    chosen = settings.planner()
    if chosen == "rule":
        state.agent = state.reporter
    elif chosen == "llm":
        state.agent = LightningAgent(planner="llm")
    if state.agent is not None:
        state.planner = chosen


@asynccontextmanager
async def lifespan(app):
    from thunder.application.queries import Queries

    state = app.state
    state.query_slots = threading.BoundedSemaphore(4)
    state.turn_slots = asyncio.Semaphore(4)
    state.planner = "unavailable"
    state.store = state.agent = state.reporter = None
    try:
        state.store = await asyncio.to_thread(AgentStore, settings.db_path())
    except (OSError, RuntimeError, sqlite3.Error) as exc:
        log.error("无法打开会话库 (%s)", type(exc).__name__)
    try:
        await asyncio.to_thread(create_agents, state)
    except (ImportError, ValueError, RuntimeError, ThunderError) as exc:
        log.error("规划器不可用 (%s)", type(exc).__name__)
    queries = await asyncio.to_thread(Queries.load)
    install(state, queries)
    try:
        await asyncio.to_thread(queries.mark_active)
    except OSError as exc:
        log.error("无法写入版本状态 (%s)", type(exc).__name__)
    del queries
    task = asyncio.create_task(poll(state))
    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
        state.queries.close()
