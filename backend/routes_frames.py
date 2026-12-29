"""全月按帧查询路由（/api/frames/{frame_idx}）：供 A 大屏在线模式消费。"""

from __future__ import annotations

from fastapi import APIRouter, Query

from backend.registry import get_registry
from thunder.config import DEFAULT_HEAD_IDX, DEFAULT_PRODUCT
from thunder.grid_utils import validate_prediction_frame_idx, validate_product_head
from thunder.schemas import FrameResponse

router = APIRouter(prefix="/api/frames", tags=["frames"])


@router.get("/{frame_idx}", response_model=FrameResponse, summary="按起报帧查询格点概率、实况与线路风险")
def get_frame(
    frame_idx: int,
    product: str = Query(default=DEFAULT_PRODUCT, description="产品线：1h_x_24 / 3h_x_8 / 1h_3h"),
    head: int = Query(default=DEFAULT_HEAD_IDX, ge=0, description="对应产品线的输出头索引"),
) -> FrameResponse:
    validate_prediction_frame_idx(frame_idx)
    validate_product_head(product, head)
    return get_registry().frame_provider.get_frame(frame_idx, product, head)
