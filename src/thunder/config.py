"""全局硬口径常量与环境变量路径配置（零 CSV 读写，不绑定任何业务技术栈）。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Final

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# 空间硬口径（任务书 & 数据字典固定约定）
# ---------------------------------------------------------------------------
GRID_ROWS: Final[int] = 65  # 自南向北递增：0..64
GRID_COLS: Final[int] = 71  # 自西向东递增：0..70
GRID_CELLS: Final[int] = GRID_ROWS * GRID_COLS  # 4,615
GRID_SIZE_KM: Final[float] = 2.0

# ---------------------------------------------------------------------------
# 时间硬口径（虚拟时间 Asia/Shanghai，15 min 一帧）
# ---------------------------------------------------------------------------
TIME_ORIGIN: Final[datetime] = datetime(2026, 6, 1, 0, 0, 0)
TIME_END: Final[datetime] = datetime(2026, 6, 30, 23, 45, 0)
TIME_MAX_EXCLUSIVE: Final[datetime] = datetime(2026, 7, 1, 0, 0, 0)
FRAME_MINUTES: Final[int] = 15
FRAME_SECONDS: Final[int] = FRAME_MINUTES * 60  # 900 s
TOTAL_FRAMES: Final[int] = 2880  # 30 天 × 96 帧/天
FRAMES_PER_DAY: Final[int] = 96
USABLE_24H_FRAMES: Final[int] = 2784  # 丢弃末尾不足 96 帧的起报时刻

# ---------------------------------------------------------------------------
# 三条产品线口径定义（仅定义官方头数与名称，不干预建模方式）
# ---------------------------------------------------------------------------
PRODUCTS: Final[dict[str, dict[str, object]]] = {
    "1h_x_24": {
        "display_name": "1h×24 逐小时风险",
        "head_count": 24,
        "head_names": tuple(f"h{k:02d}" for k in range(1, 25)),
        "frames_per_head": 4,
    },
    "3h_x_8": {
        "display_name": "3h×8 分段风险",
        "head_count": 8,
        "head_names": tuple(f"s{s:02d}_{(s - 1) * 3:02d}_{s * 3:02d}h" for s in range(1, 9)),
        "frames_per_head": 12,
    },
    "1h_3h": {
        "display_name": "1h&3h 短临双头风险",
        "head_count": 2,
        "head_names": ("0_1h", "0_3h"),
        "frames_per_head": (4, 12),
    },
}

DEFAULT_PRODUCT: Final[str] = "1h_3h"
DEFAULT_HEAD_IDX: Final[int] = 1  # 0_3h

# ---------------------------------------------------------------------------
# 线路风险官方阈值与合规声明
# ---------------------------------------------------------------------------
RISK_LEVEL_THRESHOLDS: Final[dict[str, float]] = {
    "红": 0.50,
    "橙": 0.35,
    "黄": 0.20,
}
DEFAULT_EXPOSE_THRESHOLD: Final[float] = 0.35
DEFAULT_HIST_SLOPE: Final[float] = 0.04
HIST_FAULT_CAP: Final[int] = 5

SAMPLE_STATEMENT: Final[str] = "某地区电网 10 kV 线路脱敏样本（2026）"
NON_PRODUCTION_NOTICE: Final[str] = (
    "本结果仅基于 2 km 脱敏网格样本用于教学与实训演示，不作生产调度依据，不代表单基杆塔落雷定位。"
)
DEMO_DAYS: Final[tuple[str, ...]] = ("2026-06-15", "2026-06-28")

RAW_CSV_FILES: Final[tuple[str, ...]] = (
    "lightning_points_202606.csv",
    "weather_1h_2km.csv",
    "grid_2km.csv",
    "faults.csv",
    "lines.csv",
    "towers.csv",
    "measures_library.csv",
    "regulations_index.csv",
)


@dataclass(frozen=True)
class ProjectSettings:
    """运行期路径与网关配置（通过 .env / 环境变量加载）。"""

    project_root: Path
    raw_data_dir: Path
    data_dir: Path
    processed_dir: Path
    warehouse_dir: Path
    predictions_dir: Path
    provider_mode: str
    host: str
    port: int
    cors_origins: tuple[str, ...]

    @classmethod
    def from_env(cls, project_root: Path | None = None) -> ProjectSettings:
        root = (project_root or Path(__file__).resolve().parents[2]).resolve()
        load_dotenv(root / ".env", override=False)

        raw_env = os.getenv("THUNDER_RAW_DATA_DIR", "./data/raw").strip()
        data_env = os.getenv("THUNDER_DATA_DIR", "./data").strip()

        raw_dir = Path(raw_env) if Path(raw_env).is_absolute() else (root / raw_env).resolve()
        data_dir = Path(data_env) if Path(data_env).is_absolute() else (root / data_env).resolve()

        cors_raw = os.getenv("THUNDER_CORS_ORIGINS", "*").strip()
        cors_origins = tuple(item.strip() for item in cors_raw.split(",") if item.strip()) or ("*",)

        return cls(
            project_root=root,
            raw_data_dir=raw_dir,
            data_dir=data_dir,
            processed_dir=data_dir / "processed",
            warehouse_dir=data_dir / "warehouse",
            predictions_dir=data_dir / "predictions",
            provider_mode=os.getenv("THUNDER_PROVIDER_MODE", "mock").strip().lower(),
            host=os.getenv("THUNDER_HOST", "127.0.0.1").strip(),
            port=int(os.getenv("THUNDER_PORT", "8000").strip()),
            cors_origins=cors_origins,
        )


def get_settings() -> ProjectSettings:
    """读取当前环境变量对应的项目配置。"""
    return ProjectSettings.from_env()
