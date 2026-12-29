"""系统健康检查与静态元信息路由（/api/health, /api/meta）。"""

from __future__ import annotations

from fastapi import APIRouter

from backend.registry import get_registry
from thunder.config import SAMPLE_STATEMENT, get_settings
from thunder.schemas import HealthResponse, MetaResponse

router = APIRouter(prefix="/api", tags=["system"])


@router.get("/health", response_model=HealthResponse, summary="底座与各模块接入状态检查")
def health_check() -> HealthResponse:
    settings = get_settings()
    reg = get_registry()
    return HealthResponse(
        provider_mode=settings.provider_mode,
        data_ready=bool(getattr(reg.frame_provider, "data_ready", False)),
        is_mock=bool(getattr(reg.frame_provider, "is_mock", True)),
        stream_mode=str(getattr(reg.realtime_provider, "stream_mode", "mock")),
        llm_configured=reg.agent_provider.is_llm_configured(),
        sample_statement=SAMPLE_STATEMENT,
    )


@router.get("/meta", response_model=MetaResponse, summary="网格口径、产品线与台账元信息")
def get_meta() -> MetaResponse:
    return get_registry().frame_provider.get_meta()
