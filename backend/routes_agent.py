"""M6 雷电智能体对话对接路由（C 同学领地：可替换 AgentProvider 或直接接管本文件）。"""

from __future__ import annotations

from fastapi import APIRouter

from backend.registry import get_registry
from thunder.exceptions import ValidationInputError
from thunder.schemas import AgentChatRequest, AgentChatResponse

router = APIRouter(prefix="/api/agent", tags=["agent"])


@router.post("/chat", response_model=AgentChatResponse, summary="雷电智能体研判对话接口")
def agent_chat(req: AgentChatRequest) -> AgentChatResponse:
    if not req.query.strip():
        raise ValidationInputError("问句 query 不能为空，请输入具体查询或研判问题。")
    return get_registry().agent_provider.chat(req)
