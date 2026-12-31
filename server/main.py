"""Run from the repository root with uvicorn server.main:app --workers 1."""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import time
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException

from realtime.replay_gateway import router as replay
from thunder.exceptions import ThunderError

from . import settings
from .contracts import ApiError
from .routes import data, sessions
from .runtime import lifespan

log = logging.getLogger("uvicorn.error")


def problem(request, status, code, message, **details):
    request.state.error_code = code
    return JSONResponse(
        dict(
            error=message,
            code=code,
            request_id=request.state.request_id,
            retryable=status in (429, 503)
            or code in ("REQUEST_IN_PROGRESS", "SESSION_BUSY", "LEASE_EXPIRED"),
            **details,
        ),
        status_code=status,
    )


def register_errors(app):
    @app.exception_handler(ThunderError)
    async def business(request, exc):
        details = {}
        if exc.code == "VERSION_CHANGED":
            details["current_version"] = request.app.state.release_version
        return problem(
            request, 422 if exc.status_code == 400 else exc.status_code, exc.code, exc.message, **details
        )

    @app.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        fields = [".".join(map(str, err["loc"])) for err in exc.errors()[:8]]
        return problem(request, 422, "INVALID_INPUT", "请求参数缺失、格式错误或超出范围。", details=fields)

    @app.exception_handler(HTTPException)
    async def http(request, exc):
        if exc.status_code == 404:
            return problem(request, 404, "NOT_FOUND", "未找到对应资源。")
        return problem(request, exc.status_code, "HTTP_ERROR", "请检查请求地址和方法。")

    @app.exception_handler(sqlite3.Error)
    async def database(request, exc):
        return problem(request, 503, "STORE_UNAVAILABLE", "会话存储暂不可用，请稍后重试。")


class RequestScope:
    """Pure ASGI middleware preserves streaming and disconnect detection."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        request = Request(scope)
        state = request.state
        state.started = time.monotonic()
        state.request_id = uuid4().hex
        state.queries = getattr(request.app.state, "queries", None)
        state.stats = {}
        status = None

        async def forward(event):
            nonlocal status
            if event["type"] == "http.response.start":
                status = event["status"]
            await send(event)

        try:
            await self.app(scope, receive, forward)
        except Exception as exc:
            if status is not None:
                raise
            log.error("请求处理失败 request_id=%s (%s)", state.request_id, type(exc).__name__)
            response = problem(request, 500, "INTERNAL_ERROR", "服务处理失败，请凭请求号核查。")
            await response(scope, receive, forward)
        finally:
            if scope["path"].startswith("/api/"):
                log.info(
                    json.dumps(
                        dict(
                            request_id=state.request_id,
                            operation=getattr(scope.get("route"), "operation_id", None),
                            version=getattr(state, "source_version", getattr(state.queries, "version", None)),
                            status=status,
                            code=getattr(state, "error_code", None),
                            trace_id=getattr(state, "trace_id", None),
                            elapsed_ms=round((time.monotonic() - state.started) * 1000, 1),
                            **state.stats,
                        ),
                        ensure_ascii=False,
                    )
                )


def create_app() -> FastAPI:
    settings.configure()
    app = FastAPI(title="雷电风险预测与智能研判", version="1.1.0", lifespan=lifespan)
    app.add_middleware(RequestScope)
    origins = [
        s.strip() for s in os.getenv("THUNDER_APP_ORIGINS", "").split(",") if s.strip() and s.strip() != "*"
    ]
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_methods=["GET", "POST"],
            allow_headers=["Idempotency-Key", "X-Session-Id", "Content-Type", "Last-Event-ID"],
        )
    register_errors(app)
    errors = {code: {"model": ApiError} for code in (404, 409, 422, 429, 500, 503)}
    app.include_router(data.router, responses=errors)
    app.include_router(sessions.router, responses=errors)
    app.include_router(replay)

    @app.get("/", include_in_schema=False)
    @app.get("/index.html", include_in_schema=False)
    async def board(request: Request):
        index = settings.BOARD / "index.html"
        if not index.is_file() or not (settings.BOARD / "assets/version.json").is_file():
            return problem(request, 503, "BOARD_MISSING", "请先构建大屏。")
        return FileResponse(index, headers={"Cache-Control": "no-cache"})

    assets = settings.BOARD / "assets"
    if assets.is_dir():
        app.mount("/assets", StaticFiles(directory=assets), name="assets")
    return app


app = create_app()
