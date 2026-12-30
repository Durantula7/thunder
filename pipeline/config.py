"""B 流水线统一配置：路径、产品线、切分、随机种子与版本。

所有路径均可用环境变量覆盖，禁止在代码中写入外部服务密钥。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parents[1]

# 原始文件
RAW_FILES: tuple[str, ...] = (
    "lightning_points_202606.csv",
    "weather_1h_2km.csv",
    "grid_2km.csv",
    "faults.csv",
    "lines.csv",
    "towers.csv",
    "measures_library.csv",
    "regulations_index.csv",
)
LIGHTNING_FILE = RAW_FILES[0]
WEATHER_FILE = RAW_FILES[1]


def _has_all_raw_files(path: Path) -> bool:
    return all((path / name).is_file() for name in RAW_FILES)


def _first_existing(candidates: list[Path]) -> Path:
    for path in candidates:
        if _has_all_raw_files(path):
            return path.resolve()
    for path in candidates:
        if path.exists():
            return path.resolve()
    return candidates[0].resolve()


def resolve_raw_dir() -> Path:
    """定位 8 个原始 CSV 所在目录。"""
    env = os.getenv("THUNDER_RAW_DATA_DIR", "").strip()
    if env:
        p = Path(env)
        return p if p.is_absolute() else (REPO_ROOT / p).resolve()
    return _first_existing(
        [
            REPO_ROOT / "data" / "raw",
            REPO_ROOT.parent / "能源信息系统设计综合实践" / "02_原始数据",
            REPO_ROOT / "能源信息系统设计综合实践" / "02_原始数据",
        ]
    )


def _env_path(name: str, default: Path) -> Path:
    value = os.getenv(name, "").strip()
    if not value:
        return default.resolve()
    p = Path(value)
    return p if p.is_absolute() else (REPO_ROOT / p).resolve()


RAW_DIR: Path = resolve_raw_dir()
DATA_DIR: Path = _env_path("THUNDER_DATA_DIR", REPO_ROOT / "data")
PROCESSED_DIR: Path = DATA_DIR / "processed"
WAREHOUSE_DIR: Path = DATA_DIR / "warehouse"
ARTIFACTS_DIR: Path = _env_path("THUNDER_ARTIFACTS_DIR", REPO_ROOT / "artifacts")
RESULTS_DIR: Path = _env_path("THUNDER_RESULTS_DIR", REPO_ROOT / "results")
FIGURES_DIR: Path = _env_path("THUNDER_FIGURES_DIR", REPO_ROOT / "figures")
REPORTS_DIR: Path = REPO_ROOT / "reports"

# 默认发布版本（可用环境变量覆盖）
RELEASE_VERSION: str = os.getenv("B_RELEASE_VERSION", "202606-v1")

# 网格与时间硬口径
ROWS: int = 65
COLS: int = 71
CELLS: int = ROWS * COLS
FRAME_MINUTES: int = 15
TOTAL_FRAMES: int = 2880
FRAMES_PER_DAY: int = 96
ORIGIN_FRAMES: int = 2784  # t = 0..2783（24h 完整标签）
HISTORY_FRAMES: int = 24
HISTORY_MASK_FRAMES: int = 24
EXPECTED_TOTAL_STROKES: int = 378_741
EXPECTED_IN_GRID_STROKES: int = 372_914
EXPECTED_DAYS: int = 30
EXPECTED_WEATHER_ROWS: int = 1_416_960
EXPECTED_WEATHER_MISSING_FRACTION: float = 1.0 - EXPECTED_WEATHER_ROWS / (720 * CELLS)

# PDF 暂定切分：以 2006、2435 为分界；训练与验证要求 t+96 不跨界
TRAIN_BOUNDARY: int = 2006
VAL_BOUNDARY: int = 2435
TRAIN_END: int = TRAIN_BOUNDARY - FRAMES_PER_DAY  # 1910
VAL_END: int = VAL_BOUNDARY - FRAMES_PER_DAY  # 2339

# 三条产品线；head 编号从 0 开始
PRODUCTS: dict[str, dict[str, object]] = {
    "h1x24": {
        "head_count": 24,
        "head_names": tuple(f"h{h:02d}" for h in range(24)),
        "windows": tuple((4 * h, 4) for h in range(24)),
        "description": "24 个逐小时窗，头 h 覆盖 [t+4h, t+4h+4)",
    },
    "h3x8": {
        "head_count": 8,
        "head_names": tuple(f"h{h:02d}" for h in range(8)),
        "windows": tuple((12 * h, 12) for h in range(8)),
        "description": "8 个三小时窗，头 h 覆盖 [t+12h, t+12h+12)",
    },
    "near": {
        "head_count": 2,
        "head_names": ("h0_0_1h", "h1_0_3h"),
        "windows": ((0, 4), (0, 12)),
        "description": "0 头为未来 1 小时，1 头为未来 3 小时",
    },
}

PRODUCT_ORDER: tuple[str, ...] = ("h1x24", "h3x8", "near")
FEATURE_CHANNELS: int = 24
SEEDS: tuple[int, ...] = (42, 2026)

# 评测域
PRIMARY_DOMAIN: str = "all_4615"
AUX_DOMAIN: str = "weather_1968"


@dataclass(frozen=True)
class CalibrationConfig:
    n_bins: int = 15
    max_platt_samples: int = 300_000
    max_isotonic_samples: int = 300_000
    random_seed: int = 42


CALIBRATION = CalibrationConfig()


def ensure_working_dirs() -> None:
    for path in (PROCESSED_DIR, WAREHOUSE_DIR, ARTIFACTS_DIR, RESULTS_DIR, FIGURES_DIR, REPORTS_DIR):
        path.mkdir(parents=True, exist_ok=True)
