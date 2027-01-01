"""B / M3：完整 swin_m 级 Swin-V2 + 局部 MoE 的 GPU 训练入口。

模式：
  smoke    : 少量样本 1 epoch 快速验证（隔离到 results/releases/smoke-swin_m）
  official : 三产品 baseline ×2 种子（seed42 为正式发布，seed2026 为复验）
  all      : 全部 16 个概率模型 run（三产品 6 + near 5 个消融变体 ×2）
  aux      : near 次数/强度辅助头（DFL+Gamma vs NB+Gamma）×2 种子
  transformer : 2 层 4 头因果 Transformer 基准 ×2 种子（PPT P22–P26）

示例：
  python scripts/06_train_swin_m.py --mode smoke --device cuda
  python scripts/06_train_swin_m.py --mode official --device cuda --epochs 20
  python scripts/06_train_swin_m.py --mode all --device cuda --epochs 20
  python scripts/06_train_swin_m.py --mode aux --device cuda --epochs 20
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description="完整 swin_m 训练（B/M3，GPU）")
    parser.add_argument("--mode", choices=["smoke", "official", "all", "aux", "transformer"], default="smoke")
    parser.add_argument("--device", default=os.environ.get("TRAIN_DEVICE", "cuda"))
    parser.add_argument("--precision", default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--drop-path", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 2026])
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-steps-per-epoch", type=int, default=0)
    parser.add_argument("--no-grad-checkpoint", action="store_true")
    parser.add_argument("--release-version", default="202606-v2")
    parser.add_argument("--variants", nargs="+", default=None, help="只跑指定变体")
    parser.add_argument("--products", nargs="+", default=None, help="只跑指定产品")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-cache", action="store_true", help="跳过特征缓存构建检查（缓存必须已存在）")
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=0)
    parser.add_argument("--test-limit", type=int, default=0)
    args = parser.parse_args()

    import torch
    from pipeline import data_prep as D
    from pipeline import swin_m_train as T
    from pipeline.utils import read_json

    if not args.skip_cache:
        print("[swin_m] ensuring 27-channel feature cache ...", flush=True)
        T.ensure_feature_cache()
    feature_path = T.feature_cache_path()
    if not feature_path.exists():
        raise SystemExit(f"缺少特征缓存: {feature_path}")
    if args.mode == "aux":
        print("[swin_m] ensuring aux target cache ...", flush=True)
        dfl_meta = T.ensure_aux_target_cache()
    else:
        dfl_meta = T.ensure_aux_target_cache() if T.aux_cache_paths()["dfl"].exists() else {}
        if args.mode == "aux":
            dfl_meta = T.ensure_aux_target_cache()

    split = D.get_split()
    common = dict(
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        seeds=args.seeds,
        device=args.device,
        precision=args.precision,
        num_workers=args.num_workers,
        grad_checkpoint=not args.no_grad_checkpoint,
        release_version=args.release_version,
        max_steps_per_epoch=args.max_steps_per_epoch,
        patience=args.patience,
    )

    if args.mode == "smoke":
        specs = [
            T.SwinTrainSpec(
                product="near",
                variant="baseline",
                seed=42,
                epochs=args.epochs if args.epochs != 20 else 1,
                batch_size=args.batch_size,
                grad_accum=1,
                lr=args.lr,
                weight_decay=args.weight_decay,
                dropout=args.dropout,
                drop_path=args.drop_path,
                patience=1,
                device=args.device,
                precision=args.precision,
                num_workers=args.num_workers,
                grad_checkpoint=not args.no_grad_checkpoint,
                release_version="smoke-swin_m",
                train_limit=args.train_limit or 8,
                val_limit=args.val_limit or 16,
                test_limit=args.test_limit or 8,
                official=False,
            )
        ]
        force = True
    elif args.mode == "official":
        specs = [
            s
            for s in T.all_specs(**common)
            if s.variant == "baseline" and s.seed in set(args.seeds)
        ]
        if args.products:
            specs = [s for s in specs if s.product in set(args.products)]
        force = args.force
    elif args.mode == "all":
        specs = T.all_specs(**common)
        if args.variants:
            allowed = set(T.LOSS_VARIANTS)
            unknown = set(args.variants) - allowed
            if unknown:
                raise SystemExit(f"未知 --variants: {sorted(unknown)}")
            specs = [s for s in specs if s.variant in set(args.variants)]
        if args.products:
            specs = [s for s in specs if s.product in set(args.products)]
        force = args.force
    elif args.mode == "aux":
        specs = T.aux_specs(**common)
        if args.variants:
            specs = [s for s in specs if s.variant in set(args.variants)]
        force = args.force
    elif args.mode == "transformer":
        from pipeline import transformer_baseline as TR

        specs = TR.specs_from_args(args)
        force = args.force
    else:
        raise SystemExit("未知 mode")

    print(f"[swin_m] mode={args.mode} runs={len(specs)} device={args.device} precision={args.precision} epochs={args.epochs} batch={args.batch_size}x{args.grad_accum}", flush=True)
    results = []
    for idx, spec in enumerate(specs, start=1):
        print(f"[swin_m] ({idx}/{len(specs)}) {spec.run_id} official={getattr(spec, 'official', False)}", flush=True)
        if args.mode == "aux" or getattr(spec, "is_aux_task", False):
            res = T.train_aux_and_evaluate(spec, split, feature_path=feature_path, dfl_meta=dfl_meta, force=force)
            print(
                f"[swin_m/aux] done {spec.run_id}: test count_nll={res['test']['count_nll']:.4f} "
                f"count_mae={res['test']['count_mae']:.4f} gamma_nll={res['test']['gamma_nll']:.4f} "
                f"intensity_mae={res['test']['intensity_mae']:.4f} train={res['train_seconds']}s",
                flush=True,
            )
        elif args.mode == "transformer":
            from pipeline import transformer_baseline as TR

            res = TR.train_and_evaluate_transformer(spec, split, feature_path=feature_path, force=force)
            print(
                f"[transformer] done {spec.run_id}: val_csi={res['val_macro']['csi']:.4f} "
                f"test_csi={res['test_macro']['csi']:.4f} train={res['train_seconds']}s",
                flush=True,
            )
        else:
            res = T.train_and_evaluate(spec, split, feature_path=feature_path, force=force)
            print(
                f"[swin_m] done {spec.run_id}: val_csi={res['val_macro']['csi']:.4f} "
                f"test_csi={res['test_macro']['csi']:.4f} params={res['parameter_count']} train={res['train_seconds']}s",
                flush=True,
            )
        results.append(res)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print(f"[swin_m] finished {len(results)} runs", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
