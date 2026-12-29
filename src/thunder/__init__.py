"""公共底座核心包：仅包含任务书不可妥协的时空口径、纯换算工具、官方风险公式与接口契约。"""

from thunder.config import (
    DEFAULT_EXPOSE_THRESHOLD,
    DEMO_DAYS,
    FRAME_MINUTES,
    FRAME_SECONDS,
    GRID_CELLS,
    GRID_COLS,
    GRID_ROWS,
    GRID_SIZE_KM,
    PRODUCTS,
    ProjectSettings,
    RISK_LEVEL_THRESHOLDS,
    SAMPLE_STATEMENT,
    TIME_END,
    TIME_MAX_EXCLUSIVE,
    TIME_ORIGIN,
    TOTAL_FRAMES,
    USABLE_24H_FRAMES,
    get_settings,
)
from thunder.exceptions import (
    DataNotReadyError,
    ResourceNotFoundError,
    ThunderError,
    ToolInputError,
    ValidationInputError,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "GRID_ROWS",
    "GRID_COLS",
    "GRID_CELLS",
    "GRID_SIZE_KM",
    "TIME_ORIGIN",
    "TIME_END",
    "TIME_MAX_EXCLUSIVE",
    "FRAME_MINUTES",
    "FRAME_SECONDS",
    "TOTAL_FRAMES",
    "USABLE_24H_FRAMES",
    "PRODUCTS",
    "RISK_LEVEL_THRESHOLDS",
    "DEFAULT_EXPOSE_THRESHOLD",
    "SAMPLE_STATEMENT",
    "DEMO_DAYS",
    "ProjectSettings",
    "get_settings",
    "ThunderError",
    "ValidationInputError",
    "ResourceNotFoundError",
    "DataNotReadyError",
    "ToolInputError",
]
