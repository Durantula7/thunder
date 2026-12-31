"""Request orchestration. Run tools without a database transaction or write permission."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from uuid import uuid4

from thunder.exceptions import DataNotReadyError, ThunderError
from thunder.storage.sqlite import AgentStore, Lease

from .reports import report_key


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
) -> dict:
    """Replay first. Only a verified response may cross the atomic commit boundary."""
    chat = operation == "chat"
    deadline = started + (52 if chat else 15)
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
            await asyncio.to_thread(store.abandon, lease)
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
            task = agent.chat(
                q,
                payload["message"],
                payload.get("context"),
                lease.state,
                trace_id,
                deadline,
                max_iterations=max_iterations,
            )
        else:
            task = agent.report(q, payload, trace_id, deadline)
        result = await run_connected(task, work_until, disconnected)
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
        )
    except BaseException:
        await asyncio.shield(asyncio.to_thread(store.abandon, lease))
        raise
