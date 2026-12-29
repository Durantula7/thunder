"""全项目统一中文业务异常层次（供后端路由与 M6 工具共用，避免对外暴露原始堆栈）。"""

from __future__ import annotations

from typing import Any


class ThunderError(Exception):
    """项目基础业务异常，携带清晰中文提示与标准错误码。"""

    def __init__(
        self,
        message: str,
        *,
        code: str = "THUNDER_ERROR",
        status_code: int = 400,
        detail: Any = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code
        self.detail = detail


class ValidationInputError(ThunderError):
    """入参缺失、格式非法或范围越界。"""

    def __init__(self, message: str, *, detail: Any = None) -> None:
        super().__init__(message, code="VALIDATION_ERROR", status_code=400, detail=detail)


class ResourceNotFoundError(ThunderError):
    """请求的线路、帧号或资源不存在。"""

    def __init__(self, message: str, *, detail: Any = None) -> None:
        super().__init__(message, code="NOT_FOUND", status_code=404, detail=detail)


class DataNotReadyError(ThunderError):
    """依赖的离线数据或预测产物尚未生成。"""

    def __init__(self, message: str, *, detail: Any = None) -> None:
        super().__init__(message, code="DATA_NOT_READY", status_code=503, detail=detail)


class ToolInputError(ThunderError):
    """M6 智能体工具入参错误（由 tools 节点捕获转为 {ok: false, tool, error}）。"""

    def __init__(self, message: str, *, detail: Any = None) -> None:
        super().__init__(message, code="TOOL_INPUT_ERROR", status_code=400, detail=detail)
