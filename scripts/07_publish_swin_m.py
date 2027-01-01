"""生成完整 swin_m（202606-v2）报告并发布 artifacts/202606-v2/。

用法：
  python scripts/07_publish_swin_m.py --version 202606-v2 --skip-publish
  python scripts/07_publish_swin_m.py --version 202606-v2
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description="swin_m v2 报告与发布")
    parser.add_argument("--version", default="202606-v2")
    parser.add_argument("--skip-publish", action="store_true")
    args = parser.parse_args()

    from pipeline import swin_m_report as R

    info = R.generate_v2_reports(args.version)
    print(f"[swin_m/report] reports -> {info['release_dir']} runs={info['runs']}")
    if not args.skip_publish:
        final = R.publish_v2_artifact(args.version)
        print(f"[swin_m/publish] artifacts -> {final}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
