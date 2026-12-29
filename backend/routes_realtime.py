"""M5 实时回放与流式链路 SSE 对接路由（B 同学领地：可替换 RealtimeProvider 或直接接管本文件）。"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

from fastapi import APIRouter, Query, Request
from fastapi.responses import StreamingResponse

from backend.registry import get_registry
from thunder.config import DEFAULT_HEAD_IDX, DEFAULT_PRODUCT, DEMO_DAYS
from thunder.exceptions import ValidationInputError
from thunder.grid_utils import day_to_frame_range, validate_product_head

router = APIRouter(prefix="/api/realtime", tags=["realtime"])


@router.get("/stream", summary="SSE 实时回放帧推送流")
async def realtime_stream(
    request: Request,
    mode: str = Query(default="auto", description="回放模式：auto / local / kafka"),
    day: str = Query(default=DEMO_DAYS[0], description="回放虚拟日期，默认 2026-06-15"),
    speed: float = Query(default=1.0, gt=0.0, le=200.0, description="回放倍速"),
    start: int = Query(default=0, ge=0, lt=96, description="当日内起始帧偏移（0..95）"),
    loop: bool = Query(default=False, description="有限回放结束后是否循环"),
    product: str = Query(default=DEFAULT_PRODUCT, description="产品线：1h_x_24 / 3h_x_8 / 1h_3h"),
    head: int = Query(default=DEFAULT_HEAD_IDX, ge=0, description="输出头索引"),
    max_frames: int | None = Query(default=None, ge=1, le=2880, description="可选最大推送帧数（用于调试/压测）"),
) -> StreamingResponse:
    if mode not in {"auto", "local", "kafka"}:
        raise ValidationInputError(f"不支持的回放模式 '{mode}'，仅支持 auto / local / kafka。")
    day_to_frame_range(day)
    validate_product_head(product, head)

    provider = get_registry().realtime_provider

    async def _event_generator() -> AsyncIterator[str]:
        async for evt in provider.stream_frames(
            mode=mode,
            day=day,
            speed=speed,
            start=start,
            loop=loop,
            product=product,
            head_idx=head,
            max_frames=max_frames,
        ):
            if await request.is_disconnected():
                break
            payload = evt.model_dump_json()
            yield f"event: frame\ndata: {payload}\n\n"
            if evt.done:
                complete_payload = json.dumps(
                    {"ok": True, "done": True, "message": "历史回放已结束"},
                    ensure_ascii=False,
                )
                yield f"event: complete\ndata: {complete_payload}\n\n"
                break

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
