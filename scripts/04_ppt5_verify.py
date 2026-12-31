"""B / M3：PPT 第 5 章覆盖核验（Transformer/Swin/MoE 与损失函数）。

用法（仓库根目录）：
    python scripts/04_ppt5_verify.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    from pipeline.ppt5 import run_ppt5_checks

    res = run_ppt5_checks()
    summary = {
        "ok": res["ok"],
        "transformer": res["transformer"]["ok"],
        "swin": res["swin"]["ok"],
        "moe": res["moe"]["ok"],
        "losses": res["losses"]["ok"],
        "coverage": "results/ppt5_coverage.json",
        "report": "results/ppt5_report.md",
    }
    print("[PPT5]", json.dumps(summary, ensure_ascii=False))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
