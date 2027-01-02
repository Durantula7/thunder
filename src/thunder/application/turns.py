"""Request orchestration. Run tools without a database transaction or write permission."""

from __future__ import annotations

import asyncio
import inspect
import json
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from uuid import uuid4

from thunder.exceptions import DataNotReadyError, ThunderError
from thunder.storage.sqlite import AgentStore, Lease

from .evidence import conditions, public_record, render, sources
from .reports import prepare_report, report_key

_LINE_HINT_RE = re.compile(r"\b(FDR-(?:0[1-9]|10))\b", re.IGNORECASE)


def format_sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, allow_nan=False)}\n\n"


def _extract_line_hints(payload: dict) -> list[str]:
    found = [m.upper() for m in _LINE_HINT_RE.findall(str(payload.get("message") or ""))]
    for field in ("context", "board_hint"):
        ctx = payload.get(field)
        if isinstance(ctx, dict) and isinstance(ctx.get("line_id"), str):
            for m in _LINE_HINT_RE.findall(ctx["line_id"]):
                found.append(m.upper())
    return list(dict.fromkeys(found))


async def _recall_for_chat(store: AgentStore, principal_id: str, payload: dict) -> dict | None:
    if not hasattr(store, "recall_memories"):
        return None
    return await asyncio.to_thread(
        store.recall_memories,
        principal_id,
        line_ids=_extract_line_hints(payload) or None,
        query_text=payload["message"],
    )


def _build_chat_kwargs(
    chat_fn: Callable,
    *,
    max_iterations: int = 6,
    recalled_memories: dict | None = None,
    board_hint: dict | None = None,
    emit: Callable | None = None,
) -> dict:
    sig = inspect.signature(chat_fn)
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    kwargs: dict = {}
    if has_var_kw or "max_iterations" in params:
        kwargs["max_iterations"] = max_iterations
    if has_var_kw or "recalled_memories" in params:
        kwargs["recalled_memories"] = recalled_memories
    if has_var_kw or "board_hint" in params:
        kwargs["board_hint"] = board_hint
    if emit is not None and (has_var_kw or "emit" in params):
        kwargs["emit"] = emit
    return kwargs


async def _safe_abandon(store: AgentStore, lease: Lease) -> None:
    try:
        await asyncio.shield(asyncio.to_thread(store.abandon, lease))
    except RuntimeError:
        store.abandon(lease)


async def _verify_and_commit(
    store: AgentStore,
    q,
    lease: Lease,
    *,
    chat: bool,
    session_id: str,
    payload: dict,
    trace_id: str,
    result: dict,
    validate: Callable,
    deadline: float,
    started: float,
    disconnected: Callable[[], Awaitable[bool]] | None,
    principal_id: str,
) -> dict:
    draft = result.get("draft")
    answer = result.get("chat")
    if chat:
        if not answer or answer["trace_id"] != trace_id or answer["version"] != q.version:
            raise ValueError("答复与请求不匹配")
        answer.update(request_id=lease.request_id, session_id=session_id)
        if answer.get("report_id") and not draft:
            raise ValueError("未确认的报告号")
    elif not draft:
        raise DataNotReadyError("报告缺少完整证据。")
    business_key = None
    if draft:
        if (
            draft["version"] != q.version
            or not draft["evidence"]
            or not draft["markdown"].strip()
            or (answer and (answer["status"] != "answered" or answer["report_id"] != draft["report_id"]))
        ):
            raise ValueError("报告不满足发布条件")
        business_key = report_key(draft)
        if draft["trace_id"] == trace_id:
            draft["request_id"] = lease.request_id
        else:
            saved = await asyncio.to_thread(store.report_for_key, session_id, business_key)
            if not saved or saved["report_id"] != draft["report_id"]:
                raise ValueError("报告不属于当前会话")
    validate(result, lease, trace_id)
    if disconnected and await disconnected():
        raise ThunderError("连接已关闭，未保存结果。", code="DISCONNECTED", status_code=503)
    return await asyncio.to_thread(
        store.commit,
        lease,
        trace_id=trace_id,
        result=result,
        deadline=deadline,
        elapsed_ms=(time.monotonic() - started) * 1000,
        message=payload.get("message"),
        business_key=business_key,
        principal_id=principal_id,
        episodes=result.get("episodes"),
        memory_ops=result.get("memory_ops"),
    )


async def run_connected(work: Awaitable, deadline: float, disconnected: Callable[[], Awaitable[bool]] | None):
    task = asyncio.ensure_future(work)
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ThunderError("请求超时，请稍后重试。", code="TIMEOUT", status_code=503)
            done, _ = await asyncio.wait([task], timeout=min(remaining, 0.15) if disconnected else remaining)
            if disconnected and await disconnected():
                raise ThunderError("连接已关闭，未保存结果。", code="DISCONNECTED", status_code=503)
            if done:
                return task.result()
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def execute(
    store: AgentStore,
    q,
    agent,
    *,
    operation: str,
    session_id: str,
    payload: dict,
    request_id: str,
    started: float,
    validate: Callable,
    key: str | None = None,
    expected: str | None = None,
    disconnected=None,
    max_iterations: int = 6,
    principal_id: str = "default",
) -> dict:
    """Replay first. Only a verified response may cross the atomic commit boundary."""
    chat = operation == "chat"
    deadline = started + (70 if chat else 15)
    ticket = asyncio.create_task(
        asyncio.to_thread(
            store.reserve,
            operation,
            q.version,
            request_id,
            session_id=session_id,
            payload=payload,
            key=key,
            expected=expected,
        )
    )
    try:
        lease = await asyncio.shield(ticket)
    except asyncio.CancelledError:
        lease = await ticket
        if isinstance(lease, Lease):
            await _safe_abandon(store, lease)
        raise
    if isinstance(lease, dict):
        return lease
    try:
        if agent is None:
            raise DataNotReadyError("规划器不可用，请检查服务配置。")
        if q.mode == "unavailable":
            raise DataNotReadyError("缺少可信数据，请检查发布目录与实况源。")
        trace_id = uuid4().hex
        work_until = deadline - 3
        if chat:
            recalled = await _recall_for_chat(store, principal_id, payload)
            chat_kwargs = _build_chat_kwargs(
                agent.chat,
                max_iterations=max_iterations,
                recalled_memories=recalled,
                board_hint=payload.get("board_hint"),
            )
            task = agent.chat(
                q,
                payload["message"],
                payload.get("context"),
                lease.state,
                trace_id,
                deadline,
                **chat_kwargs,
            )
        else:
            task = agent.report(q, payload, trace_id, deadline)
        result = await run_connected(task, work_until, disconnected)
        return await _verify_and_commit(
            store,
            q,
            lease,
            chat=chat,
            session_id=session_id,
            payload=payload,
            trace_id=trace_id,
            result=result,
            validate=validate,
            deadline=deadline,
            started=started,
            disconnected=disconnected,
            principal_id=principal_id,
        )
    except BaseException:
        await _safe_abandon(store, lease)
        raise


async def execute_stream(
    store: AgentStore,
    q,
    agent,
    *,
    session_id: str,
    payload: dict,
    request_id: str,
    started: float,
    validate: Callable,
    key: str | None = None,
    expected: str | None = None,
    disconnected: Callable[[], Awaitable[bool]] | None = None,
    max_iterations: int = 6,
    principal_id: str = "default",
) -> AsyncIterator[str]:
    """Safe SSE generator: replay first, stream status/steps live, verify & commit atomically before done."""
    deadline = started + 70
    ticket = asyncio.create_task(
        asyncio.to_thread(
            store.reserve,
            "chat",
            q.version,
            request_id,
            session_id=session_id,
            payload=payload,
            key=key,
            expected=expected,
        )
    )
    try:
        lease = await asyncio.shield(ticket)
    except asyncio.CancelledError:
        lease = await ticket
        if isinstance(lease, Lease):
            await _safe_abandon(store, lease)
        raise

    if isinstance(lease, dict):
        yield format_sse("done", lease)
        return

    committed_ok = False
    stream_started = False
    try:
        if agent is None:
            raise DataNotReadyError("规划器不可用，请检查服务配置。")
        if q.mode == "unavailable":
            raise DataNotReadyError("缺少可信数据，请检查发布目录与实况源。")

        recalled = await _recall_for_chat(store, principal_id, payload)
        stream_started = True
        yield format_sse(
            "agent_status",
            {
                "agent": "orchestrator",
                "phase": "memory_recall",
                "message": "已装载会话与持久化记忆，准备启动研判…",
            },
        )

        trace_id = uuid4().hex
        work_until = deadline - 3
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict] = asyncio.Queue()
        pending_answer_chunks: list[dict] = []

        def queue_emit(item: dict) -> None:
            if isinstance(item, dict) and item.get("event") in (
                "agent_status",
                "tool_step",
                "thread_node",
                "report_meta",
                "report_chunk",
                "answer_chunk",
            ):
                loop.call_soon_threadsafe(queue.put_nowait, item)

        chat_kwargs = _build_chat_kwargs(
            agent.chat,
            max_iterations=max_iterations,
            recalled_memories=recalled,
            board_hint=payload.get("board_hint"),
            emit=queue_emit,
        )
        chat_task = asyncio.ensure_future(
            agent.chat(
                q,
                payload["message"],
                payload.get("context"),
                lease.state,
                trace_id,
                deadline,
                **chat_kwargs,
            )
        )
        queue_getter: asyncio.Task | None = None
        try:
            while True:
                while not queue.empty():
                    item = queue.get_nowait()
                    if item["event"] == "answer_chunk":
                        pending_answer_chunks.append(item["data"])
                    else:
                        yield format_sse(item["event"], item["data"])

                if chat_task.done():
                    while not queue.empty():
                        item = queue.get_nowait()
                        if item["event"] == "answer_chunk":
                            pending_answer_chunks.append(item["data"])
                        else:
                            yield format_sse(item["event"], item["data"])
                    result = chat_task.result()
                    break

                if disconnected and await disconnected():
                    raise ThunderError("连接已关闭，未保存结果。", code="DISCONNECTED", status_code=503)

                remaining = work_until - time.monotonic()
                if remaining <= 0:
                    raise ThunderError("请求超时，请稍后重试。", code="TIMEOUT", status_code=503)

                if queue_getter is None or queue_getter.done():
                    queue_getter = asyncio.create_task(queue.get())

                poll_timeout = min(remaining, 0.1) if disconnected else remaining
                done_set, _ = await asyncio.wait(
                    [chat_task, queue_getter],
                    timeout=poll_timeout,
                    return_when=asyncio.FIRST_COMPLETED,
                )

                if queue_getter in done_set:
                    item = queue_getter.result()
                    queue_getter = None
                    if item["event"] == "answer_chunk":
                        pending_answer_chunks.append(item["data"])
                    else:
                        yield format_sse(item["event"], item["data"])
        finally:
            if queue_getter is not None and not queue_getter.done():
                queue_getter.cancel()
                await asyncio.gather(queue_getter, return_exceptions=True)
            if not chat_task.done():
                chat_task.cancel()
            await asyncio.gather(chat_task, return_exceptions=True)

        committed = await _verify_and_commit(
            store,
            q,
            lease,
            chat=True,
            session_id=session_id,
            payload=payload,
            trace_id=trace_id,
            result=result,
            validate=validate,
            deadline=deadline,
            started=started,
            disconnected=disconnected,
            principal_id=principal_id,
        )
        committed_ok = True

        if pending_answer_chunks:
            for chunk_data in pending_answer_chunks:
                yield format_sse("answer_chunk", chunk_data)
        else:
            yield format_sse("answer_chunk", {"delta": committed["answer"]})

        yield format_sse("done", committed)
    except ThunderError as exc:
        if not committed_ok:
            await _safe_abandon(store, lease)
        if not stream_started:
            raise
        if exc.code != "DISCONNECTED":
            err_body: dict = {
                "error": exc.message,
                "code": exc.code,
                "request_id": lease.request_id,
                "retryable": exc.status_code in (429, 503)
                or exc.code in ("REQUEST_IN_PROGRESS", "SESSION_BUSY", "LEASE_EXPIRED"),
            }
            if exc.code == "VERSION_CHANGED":
                err_body["current_version"] = q.version
            yield format_sse("error", err_body)
    except Exception:
        if not committed_ok:
            await _safe_abandon(store, lease)
        if not stream_started:
            raise
        yield format_sse(
            "error",
            {
                "error": "服务处理失败，请凭请求号核查。",
                "code": "INTERNAL_ERROR",
                "request_id": lease.request_id,
                "retryable": True,
            },
        )
    finally:
        if not committed_ok:
            await _safe_abandon(store, lease)


def _prepare_report_with_trace(
    q,
    norm_params: dict,
    trace_id: str,
    on_progress: Callable[[dict], None],
) -> dict:
    from thunder.agent.tools import execute as execute_legacy_tool

    started_cap = time.monotonic()
    cap_cid = uuid4().hex
    cap_exec = execute_legacy_tool(q, "get_data_capabilities", {}, trace_id, cap_cid)
    cap_ms = round((time.monotonic() - started_cap) * 1000, 3)

    started_rep = time.monotonic()
    rep_cid = uuid4().hex
    draft, facts = prepare_report(q, norm_params, trace_id, rep_cid, on_progress=on_progress)
    rep_ms = round((time.monotonic() - started_rep) * 1000, 3)
    rep_data = {
        "report_id": draft["report_id"],
        "markdown": draft["markdown"],
        "evidence": draft["evidence"],
        "top_line": (facts.get("E4", {}).get("data", {}).get("rank") or [{}])[0].get("line_id"),
    }
    rep_sources = sources(q, "build_report", norm_params)
    rep_summary = render("build_report", rep_data, norm_params)[:1200]
    rep_result = {
        "ok": True,
        "tool": "build_report",
        "query": norm_params,
        "data": rep_data,
        "sources": rep_sources,
        "caveats": ["2 km 教学样本，不作生产调度或单塔定位。"],
        "summary": rep_summary,
    }

    cap_res = cap_exec.result
    cap_summary = cap_res.get("summary", "")
    steps = [
        {
            "iteration": 0,
            "agent": "direct",
            "tool": "get_data_capabilities",
            "query_summary": conditions({}),
            "ok": True,
            "summary": cap_summary,
            "elapsed_ms": cap_ms,
            "sources": cap_res.get("sources", []),
            "error": None,
        },
        {
            "iteration": 0,
            "agent": "direct",
            "tool": "build_report",
            "query_summary": conditions(norm_params),
            "ok": True,
            "summary": rep_summary,
            "elapsed_ms": rep_ms,
            "sources": rep_sources,
            "error": None,
        },
    ]
    evidence = [
        public_record(
            "T1",
            cap_cid,
            trace_id,
            q.version,
            "get_data_capabilities",
            {},
            cap_res.get("sources", []),
            cap_summary,
            cap_res["data"].get("model_version"),
        ),
        *draft["evidence"],
    ]
    calls = [
        {
            "call_id": cap_cid,
            "evidence_id": "T1",
            "iteration": 0,
            "agent": "direct",
            "tool": "get_data_capabilities",
            "query": {},
            "result": cap_res,
            "facts": cap_exec.facts,
            "elapsed_ms": cap_ms,
        },
        {
            "call_id": rep_cid,
            "evidence_id": "T2",
            "iteration": 0,
            "agent": "direct",
            "tool": "build_report",
            "query": norm_params,
            "result": rep_result,
            "facts": facts,
            "elapsed_ms": rep_ms,
        },
    ]
    return {
        "steps": steps,
        "evidence": evidence,
        "calls": calls,
        "draft": draft,
        "model_calls": 0,
        "iterations": 0,
    }


async def execute_report_stream(
    store: AgentStore,
    q,
    reporter,
    *,
    session_id: str,
    payload: dict,
    request_id: str,
    started: float,
    validate: Callable,
    key: str | None = None,
    expected: str | None = None,
    disconnected: Callable[[], Awaitable[bool]] | None = None,
    principal_id: str = "default",
    prepare_fn: Callable | None = None,
) -> AsyncIterator[str]:
    """Safe SSE generator for POST /api/reports/stream with progressive 5-section chunks & atomic commit."""
    from thunder.agent.tools import normalize as normalize_legacy_tool

    deadline = started + 25
    ticket = asyncio.create_task(
        asyncio.to_thread(
            store.reserve,
            "createReport",
            q.version,
            request_id,
            session_id=session_id,
            payload=payload,
            key=key,
            expected=expected,
        )
    )
    try:
        lease = await asyncio.shield(ticket)
    except asyncio.CancelledError:
        lease = await ticket
        if isinstance(lease, Lease):
            await _safe_abandon(store, lease)
        raise

    if isinstance(lease, dict):
        yield format_sse(
            "report_chunk",
            {
                "section": "完整报告",
                "index": 5,
                "total": 5,
                "delta": lease.get("markdown", ""),
            },
        )
        yield format_sse("done", lease)
        return

    committed_ok = False
    stream_started = False
    try:
        if reporter is None:
            raise DataNotReadyError("规划器不可用，请检查服务配置。")
        if q.mode == "unavailable":
            raise DataNotReadyError("缺少可信数据，请检查发布目录与实况源。")
        try:
            norm_params = normalize_legacy_tool("build_report", payload)
        except ThunderError as exc:
            raise ThunderError(exc.message, code="INVALID_INPUT", status_code=422) from exc

        trace_id = uuid4().hex
        work_until = deadline - 3
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict] = asyncio.Queue()

        def on_progress(chunk: dict) -> None:
            if not isinstance(chunk, dict):
                return
            if isinstance(chunk.get("meta"), dict):
                loop.call_soon_threadsafe(
                    queue.put_nowait,
                    {"event": "report_meta", "data": chunk["meta"]},
                )
            loop.call_soon_threadsafe(
                queue.put_nowait,
                {
                    "event": "report_chunk",
                    "data": {
                        "section": chunk.get("section", ""),
                        "index": int(chunk.get("index", 1)),
                        "total": int(chunk.get("total", 5)),
                        "delta": chunk.get("delta", ""),
                    },
                },
            )

        runner = prepare_fn or _prepare_report_with_trace
        report_task = asyncio.ensure_future(
            asyncio.to_thread(runner, q, norm_params, trace_id, on_progress)
            if not asyncio.iscoroutinefunction(runner)
            else runner(q, norm_params, trace_id, on_progress)
        )
        queue_getter: asyncio.Task | None = None
        try:
            while True:
                while not queue.empty():
                    item = queue.get_nowait()
                    stream_started = True
                    yield format_sse(item["event"], item["data"])

                if report_task.done():
                    result = report_task.result()
                    while not queue.empty():
                        item = queue.get_nowait()
                        stream_started = True
                        yield format_sse(item["event"], item["data"])
                    break

                if disconnected and await disconnected():
                    raise ThunderError("连接已关闭，未保存结果。", code="DISCONNECTED", status_code=503)

                remaining = work_until - time.monotonic()
                if remaining <= 0:
                    raise ThunderError("请求超时，请稍后重试。", code="TIMEOUT", status_code=503)

                if queue_getter is None or queue_getter.done():
                    queue_getter = asyncio.create_task(queue.get())

                poll_timeout = min(remaining, 0.1) if disconnected else remaining
                done_set, _ = await asyncio.wait(
                    [report_task, queue_getter],
                    timeout=poll_timeout,
                    return_when=asyncio.FIRST_COMPLETED,
                )

                if queue_getter in done_set:
                    item = queue_getter.result()
                    queue_getter = None
                    stream_started = True
                    yield format_sse(item["event"], item["data"])
        finally:
            if queue_getter is not None and not queue_getter.done():
                queue_getter.cancel()
                await asyncio.gather(queue_getter, return_exceptions=True)
            if not report_task.done():
                report_task.cancel()
            await asyncio.gather(report_task, return_exceptions=True)

        committed = await _verify_and_commit(
            store,
            q,
            lease,
            chat=False,
            session_id=session_id,
            payload=payload,
            trace_id=trace_id,
            result=result,
            validate=validate,
            deadline=deadline,
            started=started,
            disconnected=disconnected,
            principal_id=principal_id,
        )
        committed_ok = True
        stream_started = True
        yield format_sse("done", committed)
    except ThunderError as exc:
        if not committed_ok:
            await _safe_abandon(store, lease)
        if not stream_started:
            raise
        if exc.code != "DISCONNECTED":
            err_body: dict = {
                "error": exc.message,
                "code": exc.code,
                "request_id": lease.request_id,
                "retryable": exc.status_code in (429, 503)
                or exc.code in ("REQUEST_IN_PROGRESS", "SESSION_BUSY", "LEASE_EXPIRED"),
            }
            if exc.code == "VERSION_CHANGED":
                err_body["current_version"] = q.version
            yield format_sse("error", err_body)
    except Exception:
        if not committed_ok:
            await _safe_abandon(store, lease)
        if not stream_started:
            raise
        yield format_sse(
            "error",
            {
                "error": "服务处理失败，请凭请求号核查。",
                "code": "INTERNAL_ERROR",
                "request_id": lease.request_id,
                "retryable": True,
            },
        )
    finally:
        if not committed_ok:
            await _safe_abandon(store, lease)

