"""Export the running contract without touching release or user data."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from server.main import create_app

if __name__ == "__main__":
    (ROOT / "docs/contracts/openapi.json").write_text(
        json.dumps(create_app().openapi(), ensure_ascii=False, indent=2) + "\n", encoding="utf8", newline="\n"
    )
