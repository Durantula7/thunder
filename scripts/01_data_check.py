"""B / M1 入口：8 个原始 CSV 校验、哈希基线、格点场重建、EDA 与粒度对比。

用法（仓库根目录）：
    python scripts/01_data_check.py
    python scripts/01_data_check.py --force-hash --no-figures
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description="B / M1 数据校验与 EDA")
    parser.add_argument("--force-hash", action="store_true", help="强制重算 8 个 CSV 的 SHA256")
    parser.add_argument("--no-figures", action="store_true", help="跳过 EDA 图件生成")
    args = parser.parse_args()

    from pipeline.config import RESULTS_DIR
    from pipeline.m1 import run_m1

    check = run_m1(force_hash=args.force_hash, make_figures=not args.no_figures)
    failed = [c["name"] for c in check["checks"] if not c["ok"]]
    print(f"[M1] checks={len(check['checks'])} passed={check['passed']} failed={failed}")
    print(f"[M1] reports -> {RESULTS_DIR / 'data_check.md'}, {RESULTS_DIR / 'data_audit.md'}")
    return 0 if check["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
