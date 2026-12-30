"""B / M3 算力门禁：训练前测前向、反向、耗时与显存/内存（PDF 第 11 页）。

用法：
    python scripts/00_compute_smoke.py
    python scripts/00_compute_smoke.py --device auto --batch-size 1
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
    parser = argparse.ArgumentParser(description="B 模型算力冒烟测试")
    parser.add_argument("--device", default="auto", help="auto / cpu / cuda")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    import torch
    from pipeline import m3

    torch.set_num_threads(max(1, args.threads))
    result = m3.run_compute_smoke(device=args.device, batch_size=args.batch_size)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
