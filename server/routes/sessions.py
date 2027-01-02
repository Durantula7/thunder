"""Session scope is enforced by storage, including historical snapshots."""

import asyncio
from typing import Annotated

from fastapi import APIRouter, Header, Query, Request
from fastapi.responses import StreamingResponse

from server import contracts as c
from server.contracts.query import Page, Version
from server.runtime import BoundQueries, busy, database
from thunder.application.turns import execute, execute_report_stream, execute_stream
from thunder.exceptions import ValidationInputError
from thunder.storage.sqlite import missing

router = APIRouter(prefix="/api", tags=["会话与报告"])
Key = Annotated[c.SessionId | None, Header(alias="Idempotency-Key")]
SessionHeader = Annotated[c.SessionId, Header(alias="X-Session-Id")]
OperatorHeader = Annotated[
    str, Header(alias="X-Operator-Id", min_length=1, max_length=128)
]


def validate(result, lease, trace_id):
    """The public schemas must validate before anything is persisted."""
    chat = result.get("chat")
    if chat:
        result["chat"] = c.Chat.model_validate(chat).model_dump(mode="json", exclude_unset=True)
    if result.get("draft"):
        result["draft"] = c.CreatedReport.model_validate(result["draft"]).model_dump(
            mode="json", exclude_unset=True
        )
    trace = c.Trace(
        version=lease.version,
        request_id=lease.request_id,
        trace_id=trace_id,
        steps=result["steps"],
        evidence=result["evidence"],
        status=chat["status"] if chat else "answered",
        model_calls=result.get("model_calls", 0),
        iterations=chat.get("iterations", 0) if chat else 0,
    ).model_dump(mode="json", exclude_unset=True)
    result.update(steps=trace["steps"], evidence=trace["evidence"])


async def write(request, operation, sid, body, key, expected, operator_id: str = "default"):
    state = request.app.state
    q = BoundQueries(state, request.state.queries, request.state.request_id, sid)
    agent = state.agent if operation == "chat" else state.reporter
    if state.turn_slots.locked():
        raise busy()

    def verify(result, lease, trace_id):
        validate(result, lease, trace_id)
        request.state.stats = {
            "model_calls": result.get("model_calls", 0),
            "iterations": (result.get("chat") or {}).get("iterations", 0),
        }

    async with state.turn_slots:
        result = await execute(
            database(state),
            q,
            agent,
            operation=operation,
            session_id=sid,
            payload=body.model_dump(exclude_unset=True),
            request_id=request.state.request_id,
            started=request.state.started,
            validate=verify,
            key=key,
            expected=expected,
            disconnected=request.is_disconnected,
            principal_id=operator_id,
        )
    request.state.trace_id = result["trace_id"]
    request.state.request_id = result["request_id"]
    request.state.source_version = result["version"]
    return result


@router.post("/sessions", response_model=c.Session, operation_id="createSession")
async def create_session(request: Request, body: c.EmptyInput, key: Key = None):
    return await asyncio.to_thread(
        database(request.app.state).reserve,
        "createSession",
        request.state.queries.version,
        request.state.request_id,
        payload=body.model_dump(),
        key=key,
    )


@router.get("/sessions", response_model=c.SessionPage, operation_id="listSessions")
async def list_sessions(
    request: Request,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    q: Annotated[str | None, Query(max_length=200)] = None,
    operator_id: OperatorHeader = "default",
):
    data = await asyncio.to_thread(
        database(request.app.state).list_sessions,
        operator_id,
        q=q or "",
        offset=offset,
        limit=limit,
    )
    return dict(data, version=request.state.queries.version, request_id=request.state.request_id)


@router.patch(
    "/sessions/{session_id}", response_model=c.SessionSummary, operation_id="updateSession"
)
async def update_session(
    request: Request,
    session_id: c.SessionId,
    body: c.SessionUpdate,
    operator_id: OperatorHeader = "default",
):
    return await asyncio.to_thread(
        database(request.app.state).update_session,
        session_id,
        operator_id,
        title=body.title,
        pinned=body.pinned,
    )


@router.delete(
    "/sessions/{session_id}", response_model=c.DeletedSession, operation_id="deleteSession"
)
async def delete_session(
    request: Request,
    session_id: c.SessionId,
    operator_id: OperatorHeader = "default",
):
    data = await asyncio.to_thread(
        database(request.app.state).delete_session,
        session_id,
        operator_id,
    )
    return dict(data, version=request.state.queries.version, request_id=request.state.request_id)


@router.post("/chat", response_model=c.Chat, operation_id="chat", response_model_exclude_unset=True)
async def chat(
    request: Request,
    body: c.ChatInput,
    params: Annotated[Version, Query()],
    key: Key = None,
    sid: Annotated[c.SessionId | None, Header(alias="X-Session-Id")] = None,
    operator_id: OperatorHeader = "default",
):
    if sid is not None and sid != body.session_id:
        raise ValidationInputError("会话头与正文不一致。")
    return await write(
        request, "chat", body.session_id, body, key, params.expected_version, operator_id
    )


@router.post(
    "/chat/stream",
    operation_id="chatStream",
    response_class=StreamingResponse,
    responses={200: {"content": {"text/event-stream": {"schema": {"type": "string"}}}}},
)
async def chat_stream(
    request: Request,
    body: c.ChatInput,
    params: Annotated[Version, Query()],
    key: Key = None,
    sid: Annotated[c.SessionId | None, Header(alias="X-Session-Id")] = None,
    operator_id: OperatorHeader = "default",
):
    if sid is not None and sid != body.session_id:
        raise ValidationInputError("会话头与正文不一致。")
    state = request.app.state
    store = database(state)
    q = BoundQueries(state, request.state.queries, request.state.request_id, body.session_id)
    if state.turn_slots.locked():
        raise busy()

    await state.turn_slots.acquire()

    def verify(result, lease, trace_id):
        validate(result, lease, trace_id)
        request.state.trace_id = trace_id
        request.state.request_id = lease.request_id
        request.state.source_version = lease.version
        request.state.stats = {
            "model_calls": result.get("model_calls", 0),
            "iterations": (result.get("chat") or {}).get("iterations", 0),
        }

    gen = execute_stream(
        store,
        q,
        state.agent,
        session_id=body.session_id,
        payload=body.model_dump(exclude_unset=True),
        request_id=request.state.request_id,
        started=request.state.started,
        validate=verify,
        key=key,
        expected=params.expected_version,
        disconnected=request.is_disconnected,
        principal_id=operator_id,
    )
    try:
        first_chunk = await anext(gen)
    except StopAsyncIteration:
        state.turn_slots.release()
        return StreamingResponse(
            iter(()),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    except BaseException:
        try:
            await gen.aclose()
        finally:
            state.turn_slots.release()
        raise

    async def stream():
        try:
            yield first_chunk
            async for chunk in gen:
                yield chunk
        finally:
            try:
                await gen.aclose()
            finally:
                state.turn_slots.release()

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/memories", response_model=c.MemoryCenter, operation_id="listMemories")
async def list_memories(
    request: Request,
    sid: SessionHeader,
    operator_id: OperatorHeader = "default",
):
    _ = sid
    data = await asyncio.to_thread(database(request.app.state).list_memories, operator_id)
    return dict(data, version=request.state.queries.version, request_id=request.state.request_id)


@router.delete(
    "/memories/{memory_id}", response_model=c.DeletedMemory, operation_id="deleteMemory"
)
async def delete_memory(
    request: Request,
    memory_id: str,
    sid: SessionHeader,
    operator_id: OperatorHeader = "default",
):
    _ = sid
    data = await asyncio.to_thread(
        database(request.app.state).delete_memory, memory_id, operator_id
    )
    return dict(data, version=request.state.queries.version, request_id=request.state.request_id)


async def page(request, sid, params, *, history):
    data = await asyncio.to_thread(
        database(request.app.state).page, sid, params.offset, params.limit, history=history
    )
    if history:
        data["session_id"] = sid
    return dict(data, version=request.state.queries.version, request_id=request.state.request_id)


@router.get(
    "/sessions/{session_id}/messages",
    response_model=c.History,
    operation_id="listMessages",
    response_model_exclude_unset=True,
)
async def history(
    request: Request, session_id: c.SessionId, sid: SessionHeader, params: Annotated[Page, Query()]
):
    if session_id != sid:
        raise missing()
    return await page(request, sid, params, history=True)


@router.get(
    "/traces/{trace_id}", response_model=c.Trace, operation_id="getTrace", response_model_exclude_unset=True
)
async def trace(request: Request, trace_id: str, sid: SessionHeader):
    data = await asyncio.to_thread(database(request.app.state).trace, sid, trace_id)
    return dict(data, request_id=request.state.request_id)


@router.post(
    "/reports", response_model=c.CreatedReport, operation_id="createReport", response_model_exclude_unset=True
)
async def create_report(
    request: Request,
    body: c.ReportRequest,
    sid: SessionHeader,
    params: Annotated[Version, Query()],
    key: Key = None,
):
    return await write(request, "createReport", sid, body, key, params.expected_version)


@router.post(
    "/reports/stream",
    operation_id="createReportStream",
    response_class=StreamingResponse,
    responses={200: {"content": {"text/event-stream": {"schema": {"type": "string"}}}}},
)
async def create_report_stream(
    request: Request,
    body: c.ReportRequest,
    sid: SessionHeader,
    params: Annotated[Version, Query()],
    key: Key = None,
    operator_id: OperatorHeader = "default",
):
    state = request.app.state
    store = database(state)
    q = BoundQueries(state, request.state.queries, request.state.request_id, sid)
    if state.turn_slots.locked():
        raise busy()

    await state.turn_slots.acquire()

    def verify(result, lease, trace_id):
        validate(result, lease, trace_id)
        request.state.trace_id = trace_id
        request.state.request_id = lease.request_id
        request.state.source_version = lease.version
        request.state.stats = {
            "model_calls": result.get("model_calls", 0),
            "iterations": 0,
        }

    gen = execute_report_stream(
        store,
        q,
        state.reporter,
        session_id=sid,
        payload=body.model_dump(exclude_unset=True),
        request_id=request.state.request_id,
        started=request.state.started,
        validate=verify,
        key=key,
        expected=params.expected_version,
        disconnected=request.is_disconnected,
        principal_id=operator_id,
    )
    try:
        first_chunk = await anext(gen)
    except StopAsyncIteration:
        state.turn_slots.release()
        return StreamingResponse(
            iter(()),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    except BaseException:
        try:
            await gen.aclose()
        finally:
            state.turn_slots.release()
        raise

    async def stream():
        try:
            yield first_chunk
            async for chunk in gen:
                yield chunk
        finally:
            try:
                await gen.aclose()
            finally:
                state.turn_slots.release()

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/reports", response_model=c.ReportPage, operation_id="listReports")
async def reports(request: Request, sid: SessionHeader, params: Annotated[Page, Query()]):
    return await page(request, sid, params, history=False)


@router.get(
    "/reports/{id}", response_model=c.Report, operation_id="getReport", response_model_exclude_unset=True
)
async def report(request: Request, id: str, sid: SessionHeader):
    return await asyncio.to_thread(database(request.app.state).report, sid, id)
