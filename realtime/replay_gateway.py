"""A's FastAPI router. C mounts this once without an extra prefix."""
import asyncio
import json
from datetime import datetime, timezone
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, Header, Query, Request
from fastapi.responses import JSONResponse, StreamingResponse

from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from pydantic import BaseModel


class ReplayProblem(BaseModel):
    request_id: str
    error: str
    code: str
    retryable: bool | None = None
    current_version: str | None = None


class ReplayStatus(BaseModel):
    version: str
    request_id: str
    source: Literal["sse", "kafka"]
    ready: bool
    watermark: str | None
    last_frame_id: int | None
    delay_ms: float | None
    message: str


def _request_id(request: Request) -> str:
    return getattr(request.state, "request_id", None) or uuid4().hex


def error(code, reason, status, request: Request | None = None, **extra):
    if request is not None:
        request.state.error_code = code
    return JSONResponse(
        {
            "error": reason,
            "code": code,
            "request_id": _request_id(request) if request is not None else uuid4().hex,
            "retryable": status == 503,
            **extra,
        },
        status_code=status,
    )


class ReplayRoute(APIRoute):
    """Keep validation errors consistent even when mounted in another app."""
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def checked(request: Request):
            try:
                return await handler(request)
            except RequestValidationError:
                return error("INVALID_INPUT", "请检查日期、起始帧、倍速与恢复游标", 422, request=request)

        return checked


router = APIRouter(route_class=ReplayRoute, responses={
    409: {"model": ReplayProblem},
    422: {"model": ReplayProblem},
    503: {"model": ReplayProblem},
})
HEADS = {"near": 2, "h1x24": 24, "h3x8": 8}


def message(event, data, seq=None):
    prefix = "" if seq is None else f"id: {seq}\n"
    return prefix + f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def position(day, start, seq):
    cycle, slot = divmod(start + seq - 1, 96)
    return cycle, slot, (day-1)*96+slot


def version_of(request):
    return getattr(request.app.state, "release_version", None)


@router.get("/api/replay/status", response_model=ReplayStatus, operation_id="getReplayStatus")
async def replay_status(request: Request, expected_version: str = Query(None)):
    version = version_of(request)
    if version and expected_version and version != expected_version:
        return error("VERSION_CHANGED", "数据已切版，请刷新", 409, request=request, current_version=version)
    unavailable = version == "unavailable"
    return dict(
        version=version or "local-sse",
        request_id=_request_id(request),
        source="sse",
        ready=not unavailable,
        watermark=None,
        last_frame_id=None,
        delay_ms=None,
        message="缺少可信数据，回放暂不可用" if unavailable else "历史帧回放",
    )


@router.get("/api/replay", operation_id="replay", response_class=StreamingResponse, responses={
    200: {"content": {"text/event-stream": {"schema": {"type": "string"}}}}
})
async def replay(request: Request, date: str=Query("2026-06-15",pattern=r"^2026-06-(0[1-9]|[12]\d|30)$"),
                 speed: float=Query(1,gt=0,allow_inf_nan=False),start: int=Query(0,ge=0,le=95),
                 loop: int=Query(0,ge=0,le=1),product: Literal["near","h1x24","h3x8"]="near",
                 head: int=Query(1,ge=0,le=23),expected_version: str=Query(None),
                 after_id: int=Query(None,ge=0),
                 last_event_id: str=Header(None,alias="Last-Event-ID",pattern=r"^[0-9]{1,18}$")):
    version=version_of(request)
    if not 0<=head<HEADS.get(product,0):
        return error("INVALID_INPUT","产品或预报时段不合法",422,request=request)
    if version and expected_version and version!=expected_version:
        return error("VERSION_CHANGED","数据已切版，请刷新",409,request=request,current_version=version)
    if version=="unavailable":
        return error("DATA_NOT_READY","缺少可信数据，回放暂不可用",503,request=request)
    after=after_id if after_id is not None else int(last_event_id or 0)
    if loop==0 and after>96-start:
        return error("CURSOR_INVALID","回放游标越界",409,request=request)
    day=int(date[-2:])
    def now():
        return datetime.now(timezone.utc).isoformat()
    async def stream():
        seq=after+1
        while loop==1 or seq<=96-start:
            if await request.is_disconnected():
                return
            cycle,slot,fid=position(day,start,seq)
            if version!=version_of(request):
                yield message("stream_error",dict(code="VERSION_CHANGED",error="数据已更新",retryable=False,next_frame_id=fid))
                return
            data=dict(frame_id=fid,frame_time=f"{date}T{slot//4:02d}:{slot%4*15:02d}:00",
                      progress=(slot+1)/96,replay_ts=now(),sequence=seq,cycle=cycle,
                      product=product,head=head,source="sse")
            if version:
                data["version"]=version
            yield message("frame",data,seq)
            seq+=1
            if loop==0 and seq>96-start:
                break
            remaining=.8/speed
            while remaining>10:
                await asyncio.sleep(10)
                yield message("heartbeat",{"server_time":now()})
                remaining-=10
            await asyncio.sleep(remaining)
        yield message("end",dict(last_frame_id=day*96-1,progress=1))

    return StreamingResponse(stream(),media_type="text/event-stream",
                             headers={"Cache-Control":"no-cache","X-Accel-Buffering":"no"})
