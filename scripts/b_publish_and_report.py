"""B 统一发布入口：校验 official runs，写 M3 报告，发布 artifacts/<version>/，刷新 M2 报告（只读汇总 A/C 交接）。

用法：
    python scripts/b_publish_and_report.py --version 202606-v1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description="B 发布 artifacts 并生成报告")
    parser.add_argument("--version", default=None)
    parser.add_argument("--skip-publish", action="store_true", help="只刷新报告，不发布")
    args = parser.parse_args()

    from pipeline import config as C
    from pipeline import m2, m3
    from pipeline.utils import read_json

    version = args.version or C.RELEASE_VERSION
    official = m3.load_official()
    if set(official) != set(C.PRODUCT_ORDER):
        raise SystemExit(f"official_runs.json 缺少产品: {set(C.PRODUCT_ORDER) - set(official)}")
    m3.write_m3_reports(official)
    if not args.skip_publish:
        final = m3.publish_artifacts(version)
        print(f"[B] published artifacts -> {final}")
    recon = read_json(C.RESULTS_DIR / "etl_reconciliation.json") if (C.RESULTS_DIR / "etl_reconciliation.json").exists() else None
    info = m2.write_m2_reports(version=version, reconciliation=recon)
    print(f"[B] M2 reports refreshed for version={version}: {info['bigdata_perf']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
