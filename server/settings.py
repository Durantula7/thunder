"""Server paths are independent from the old 0.1 Mock provider."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
BOARD = ROOT / "dashboard"


def configure():
    load_dotenv(ROOT / ".env", override=False)


def db_path() -> Path:
    results = Path(os.getenv("THUNDER_RESULTS_DIR") or ROOT / "results")
    return Path(os.getenv("AGENT_DB_PATH") or results / "runtime" / "agent_store.sqlite3")


def planner() -> str:
    return os.getenv("PLANNER", "rule").strip().lower()
