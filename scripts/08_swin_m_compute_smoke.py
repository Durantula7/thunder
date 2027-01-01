"""PDF 第 11 页算力门禁：完整 swin_m 的前向/反向/耗时/显存实测。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description="swin_m GPU 算力门禁")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[4, 8, 16, 24])
    parser.add_argument("--products", nargs="+", default=["near", "h1x24"])
    parser.add_argument("--release-version", default="202606-v2")
    parser.add_argument("--with-grad-checkpoint", action="store_true", help="同时测试开启梯度检查点")
    args = parser.parse_args()
    from pipeline.swin_m_train import run_compute_smoke_swin_m

    r = run_compute_smoke_swin_m(
        device=args.device,
        precision=args.precision,
        batch_sizes=args.batch_sizes,
        products=args.products,
        grad_checkpoint_options=(True, False) if args.with_grad_checkpoint else (False,),
        release_version=args.release_version,
    )
    print(json.dumps({"pass": r["pass"], "recommended": r["recommended"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
