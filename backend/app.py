"""统一 FastAPI 对接网关入口（CORS + 统一中文异常处理 + 业务路由 + 静态大屏挂载）。"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.routes_agent import router as agent_router
from backend.routes_frames import router as frames_router
from backend.routes_realtime import router as realtime_router
from backend.routes_system import router as system_router
from thunder.config import get_settings
from thunder.exceptions import ThunderError
from thunder.schemas import ErrorResponse


def create_app() -> FastAPI:
    """构建并返回统一 FastAPI 网关实例。"""
    settings = get_settings()
    if settings.provider_mode == "m6":
        from backend.registry import register_agent_provider
        from server.legacy_adapter import RealLightningAgentProvider

        register_agent_provider(RealLightningAgentProvider())
    app = FastAPI(
        title="某地区 10 kV 配电网雷电风险预测与智能体 — 对接网关",
        description="三人小组黑盒解耦协作底座：提供统一接口契约、CORS 支持、中文异常处理与插件式路由。",
        version="0.1.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(ThunderError)
    async def _handle_thunder_error(_request: Request, exc: ThunderError) -> JSONResponse:
        body = ErrorResponse(code=exc.code, message=exc.message, detail=exc.detail)
        return JSONResponse(status_code=exc.status_code, content=body.model_dump())

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
        body = ErrorResponse(
            code="REQUEST_VALIDATION_ERROR",
            message="请求参数校验失败，请检查字段类型、必填项与取值范围。",
            detail=exc.errors(),
        )
        return JSONResponse(status_code=400, content=body.model_dump())

    @app.exception_handler(Exception)
    async def _handle_unexpected_error(_request: Request, _exc: Exception) -> JSONResponse:
        body = ErrorResponse(
            code="INTERNAL_SERVER_ERROR",
            message="服务内部处理异常，请查看服务端日志或稍后重试。",
            detail=None,
        )
        return JSONResponse(status_code=500, content=body.model_dump())

    app.include_router(system_router)
    app.include_router(frames_router)
    app.include_router(realtime_router)
    app.include_router(agent_router)

    dashboard_dir: Path = settings.project_root / "dashboard"
    if (dashboard_dir / "index.html").is_file():

        @app.get("/", include_in_schema=False)
        @app.get("/index.html", include_in_schema=False)
        def dashboard():
            return FileResponse(dashboard_dir / "index.html")

    assets = dashboard_dir / "assets"
    if assets.is_dir():
        app.mount("/assets", StaticFiles(directory=assets), name="dashboard")

    return app


app = create_app()
