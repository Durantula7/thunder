"""B / M3 入口：near 单变量消融（no_moe / focal / weighted_bce / tversky_bce / dice_bce）与双种子复验。

默认运行全部非 official specs（baseline seed=2026、no_moe/focal/weighted_bce/tversky_bce/dice_bce 两 seed、
h1x24/h3x8 seed=2026），完成后更新消融报告、指标与校准图。

用法：
    python scripts/03_train_experiment.py
    python scripts/03_train_experiment.py --steps 956 --seeds 42 2026 --force
    python scripts/03_train_experiment.py --variants weighted_bce tversky_bce dice_bce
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
    parser = argparse.ArgumentParser(description="B / M3 消融与复验实验")
    parser.add_argument("--steps", type=int, default=956)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 2026])
    parser.add_argument("--device", default=os.environ.get("TRAIN_DEVICE", "auto"), help="auto / cpu / cuda；也可用环境变量 TRAIN_DEVICE")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--force", action="store_true", help="重跑所有实验 run")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=None,
        help="只运行指定变体（如 weighted_bce tversky_bce dice_bce）；不传则运行全部非 official 实验",
    )
    args = parser.parse_args()

    from pipeline import config as C
    from pipeline import m3

    specs = m3.experiment_specs(max_steps=args.steps, batch_size=args.batch_size, lr=args.lr, seeds=args.seeds, device=args.device)
    if args.variants:
        allowed = {"baseline", "no_moe", "focal", "weighted_bce", "tversky_bce", "dice_bce"}
        unknown = set(args.variants) - allowed
        if unknown:
            raise SystemExit(f"未知 --variants: {sorted(unknown)}；可选 {sorted(allowed)}")
        specs = [s for s in specs if s.variant in set(args.variants)]
    m3.run_suite(specs, force=args.force, skip_existing=True, thread_count=args.threads)
    official_path = C.RESULTS_DIR / "official_runs.json"
    if official_path.exists():
        official = m3.load_official()
        if set(official) == set(C.PRODUCT_ORDER):
            reports = m3.write_m3_reports(official)
            print(f"[M3] reports updated -> {reports['metrics']}, {reports['experiments']}")
    else:
        print("[M3] 尚未完成 official 训练，实验 run 已保存；请先运行 scripts/02_train_model.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
