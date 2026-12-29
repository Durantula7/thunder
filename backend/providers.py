"""对接路由插件协议（Protocol）：组员只需实现对应接口即可零侵入接入，不限制内部技术栈。"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Protocol, runtime_checkable

from thunder.schemas import (
    AgentChatRequest,
    AgentChatResponse,
    FrameResponse,
    MetaResponse,
    RealtimeFrameEvent,
)


@runtime_checkable
class FrameProvider(Protocol):
    """M1/M3/M4 帧查询与台账元信息提供者协议。"""

    is_mock: bool
    data_ready: bool

    def get_meta(self) -> MetaResponse:
        """返回网格、产品线、演示日与线路/杆塔静态元信息。"""
        ...

    def get_frame(self, frame_idx: int, product: str, head_idx: int) -> FrameResponse:
        """返回指定起报帧、产品线与输出头的完整帧载荷（含未平滑原始概率与线路风险）。"""
        ...


@runtime_checkable
class RealtimeProvider(Protocol):
    """M5 实时回放 / 流式链路提供者协议（可对接 Kafka+Flink 或本地 SSE 回放）。"""

    stream_mode: str

    def stream_frames(
        self,
        *,
        mode: str,
        day: str,
        speed: float,
        start: int,
        loop: bool,
        product: str,
        head_idx: int,
        max_frames: int | None = None,
    ) -> AsyncIterator[RealtimeFrameEvent]:
        """按历史事件时间异步产出 SSE 帧事件流。"""
        ...


@runtime_checkable
class AgentProvider(Protocol):
    """M6 雷电智能体对话提供者协议（可对接任意规划器 / LangGraph / 工作流实现）。"""

    def is_llm_configured(self) -> bool:
        """返回当前环境是否已配置外部 LLM 接口。"""
        ...

    def chat(self, req: AgentChatRequest) -> AgentChatResponse:
        """执行智能体对话并返回结构化答复、工具调用轨迹与联动字段。"""
        ...
