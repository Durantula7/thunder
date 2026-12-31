"""B / M3：PPT 第 5 章 P37–P38 次数/强度辅助头（DFL vs NB + Gamma）训练与汇总。

用法（仓库根目录）：
    python scripts/05_train_ppt5_aux.py --steps 956 --seeds 42 2026
    python scripts/05_train_ppt5_aux.py --variants dfl_gamma --force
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
    parser = argparse.ArgumentParser(description="B / M3 PPT 第 5 章次数/强度辅助头对照（DFL vs NB + Gamma）")
    parser.add_argument("--steps", type=int, default=956, help="每 epoch 最大步数；batch=2 时 956 步 ≈ 完整 train 1 epoch")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 2026])
    parser.add_argument("--variants", nargs="+", default=None, choices=["dfl_gamma", "nb_gamma"])
    parser.add_argument("--device", default=os.environ.get("TRAIN_DEVICE", "auto"), help="auto / cpu / cuda")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--force", action="store_true", help="忽略已有结果并重训")
    parser.add_argument("--summary-only", action="store_true", help="只刷新汇总报告，不训练")
    args = parser.parse_args()

    from pipeline import ppt5_aux

    if args.summary_only:
        payload = ppt5_aux.write_aux_summary()
        print(f"[PPT5-AUX] summary refreshed: ok={payload['ok']} runs={len(payload['raw_run_ids'])}")
        return 0
    specs = ppt5_aux.spec_list(
        max_steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        seeds=args.seeds,
        device=args.device,
        variants=args.variants,
    )
    results = ppt5_aux.run_aux_suite(specs, force=args.force, thread_count=args.threads)
    print(f"[PPT5-AUX] done {len(results)} runs -> results/ppt5_count_intensity.json/.md, results/ppt5_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
