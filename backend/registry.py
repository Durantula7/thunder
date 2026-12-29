"""Provider 插件注册中心：默认挂载内存 Mock，支持各模块零冲突热插拔替换。"""

from __future__ import annotations

from dataclasses import dataclass

from backend.mock_providers import MockAgentProvider, MockFrameProvider, MockRealtimeProvider
from backend.providers import AgentProvider, FrameProvider, RealtimeProvider


@dataclass
class ProviderRegistry:
    frame_provider: FrameProvider
    realtime_provider: RealtimeProvider
    agent_provider: AgentProvider


def _create_default_registry() -> ProviderRegistry:
    frame_mock = MockFrameProvider()
    return ProviderRegistry(
        frame_provider=frame_mock,
        realtime_provider=MockRealtimeProvider(frame_mock),
        agent_provider=MockAgentProvider(),
    )


_REGISTRY: ProviderRegistry = _create_default_registry()


def get_registry() -> ProviderRegistry:
    """获取当前生效的全局 Provider 注册表。"""
    return _REGISTRY


def register_frame_provider(provider: FrameProvider) -> None:
    """替换 M1/M3/M4 帧查询与元信息提供者。"""
    _REGISTRY.frame_provider = provider


def register_realtime_provider(provider: RealtimeProvider) -> None:
    """替换 M5 实时回放 / 流式链路提供者。"""
    _REGISTRY.realtime_provider = provider


def register_agent_provider(provider: AgentProvider) -> None:
    """替换 M6 雷电智能体对话提供者。"""
    _REGISTRY.agent_provider = provider


def reset_to_mocks() -> None:
    """重置全部 Provider 为默认内存 Mock（便于自动化测试隔离）。"""
    global _REGISTRY
    _REGISTRY = _create_default_registry()
