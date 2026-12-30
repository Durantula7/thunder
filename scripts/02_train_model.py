"""B / M3 入口：训练三条产品线的正式基线模型。

默认训练 3 个 official run（near / h1x24 / h3x8，baseline，seed=42），
每个 run 做 1 个 epoch（batch=2 共 956 步）。训练完成后写指标、模型卡与校准图；
如需同时发布 artifacts/<version>/，加 --publish。

用法：
    python scripts/02_train_model.py
    python scripts/02_train_model.py --steps 956 --force --publish --version 202606-v1
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description="B / M3 正式基线训练")
    parser.add_argument("--steps", type=int, default=956, help="每 epoch 最大步数；batch=2 时 956 步 ≈ 完整 train 1 epoch")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--device", default=os.environ.get("TRAIN_DEVICE", "auto"), help="auto / cpu / cuda；也可用环境变量 TRAIN_DEVICE")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--force", action="store_true", help="忽略已存在的 run 结果并重训")
    parser.add_argument("--publish", action="store_true", help="训练完成后发布 artifacts/<version>/")
    parser.add_argument("--version", default=None, help="发布版本，默认 config.RELEASE_VERSION")
    args = parser.parse_args()

    from pipeline import config as C
    from pipeline import m2, m3
    from pipeline.utils import read_json

    specs = m3.official_specs(max_steps=args.steps, batch_size=args.batch_size, lr=args.lr, seeds=args.seeds, device=args.device)
    m3.run_suite(specs, force=args.force, skip_existing=True, thread_count=args.threads)
    official = m3.load_official()
    if set(official) == set(C.PRODUCT_ORDER):
        reports = m3.write_m3_reports(official)
        print(f"[M3] reports -> {reports['metrics']}, {reports['experiments']}")
    if args.publish:
        version = args.version or C.RELEASE_VERSION
        final = m3.publish_artifacts(version)
        recon = read_json(C.RESULTS_DIR / "etl_reconciliation.json") if (C.RESULTS_DIR / "etl_reconciliation.json").exists() else None
        m2.write_m2_reports(version=version, reconciliation=recon)
        print(f"[M3] published -> {final} (release={version})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
