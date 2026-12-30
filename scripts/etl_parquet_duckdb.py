"""B / M2 入口：Parquet 分区、DuckDB 视图、逐帧逐格对账、质量门与血缘。

用法：
    python scripts/etl_parquet_duckdb.py
    python scripts/etl_parquet_duckdb.py --force --publish-version 202606-v1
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
    parser = argparse.ArgumentParser(description="B / M2 列式入仓与对账")
    parser.add_argument("--force", action="store_true", help="强制重写 events/tables 并重算对账")
    parser.add_argument("--publish-version", default=None, help="报告中引用的版本号（默认 v0-data 版本）")
    args = parser.parse_args()

    from pipeline.m2 import V0_VERSION, run_m2

    result = run_m2(version=V0_VERSION, force=args.force, publish_version=args.publish_version or V0_VERSION)
    recon = result["reconciliation"]
    print(f"[M2] etl rows={result['etl']['events_rows']} partitions={result['etl']['event_partitions']}")
    print(f"[M2] reconciliation all_ok={recon['all_ok']} counts_equal={recon['counts_equal_all_frames_cells']} max_abs_equal={recon['max_abs_equal_all_frames_cells']}")
    print(json.dumps(recon, ensure_ascii=False, indent=2))
    return 0 if recon["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
