"""容器内 setup 完成后的自检：确认数据卷已导入且可读。"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import duckdb
import numpy as np

REPO = Path("/app")
RELEASE = os.environ.get("B_RELEASE_VERSION", "202606-v1")


def main() -> int:
    ok = True
    processed = REPO / "data" / "processed"
    artifacts = REPO / "artifacts"

    grid = processed / "lightning_grid_15min.npz"
    if grid.exists():
        d = np.load(grid, allow_pickle=False)
        total = int(np.asarray(d["counts"]).sum())
        shape = tuple(d["counts"].shape)
        print(f"[verify] grid field: {shape}, total={total}")
        ok = ok and total == 372_914 and shape == (2880, 65, 71)
    else:
        print("[verify] ERROR: missing data/processed/lightning_grid_15min.npz")
        ok = False

    labels = processed / "labels"
    for product in ("h1x24", "h3x8", "near"):
        p = labels / f"{product}.npy"
        print(f"[verify] labels/{product}.npy: {'OK' if p.exists() else 'MISSING'}")
        ok = ok and p.exists()

    db = REPO / "data" / "warehouse" / "thunder.duckdb"
    if db.exists():
        con = duckdb.connect(str(db), read_only=True)
        try:
            n_events = int(con.execute("SELECT COUNT(*) FROM b_warehouse.events").fetchone()[0])
            n_in = int(con.execute("SELECT COUNT(*) FROM b_warehouse.events WHERE in_grid = 1").fetchone()[0])
        finally:
            con.close()
        print(f"[verify] DuckDB events={n_events}, in_grid={n_in}")
        ok = ok and n_events == 378_741 and n_in == 372_914
    else:
        print("[verify] ERROR: missing data/warehouse/thunder.duckdb")
        ok = False

    v0 = artifacts / "202606-v0-data"
    v0_marker = v0 / ".etl_complete.json"
    if v0_marker.exists():
        info = json.loads(v0_marker.read_text(encoding="utf-8"))
        print(f"[verify] v0-data: partitions={info.get('event_partitions')}, tables={len(info.get('tables', {}))}")
        ok = ok and info.get("event_partitions") == 30 and len(info.get("tables", {})) == 7
    else:
        print("[verify] ERROR: missing artifacts/202606-v0-data/.etl_complete.json")
        ok = False

    manifest = artifacts / RELEASE / "manifest.json"
    if manifest.exists():
        m = json.loads(manifest.read_text(encoding="utf-8"))
        print(f"[verify] full release {RELEASE}: schema={m.get('schema')}, products entries={len(m.get('products', []))}")
        ok = ok and m.get("schema") == "v1" and len(m.get("products", [])) == 87
    else:
        print(f"[verify] WARN: full release {RELEASE}/manifest.json not present; only data import finished.")
        print(f"[verify]       (run setup.bat --train or provide prebuilt artifacts/{RELEASE}/ to enable prediction serving)")

    results_dir = Path(os.environ.get("THUNDER_RESULTS_DIR", "/app/results"))
    quality = results_dir / "data_quality.json"
    if quality.exists():
        q = json.loads(quality.read_text(encoding="utf-8"))
        print(f"[verify] {quality}; gates={[(g.get('gate'), g.get('status')) for g in q.get('gates', [])]}")
    else:
        print(f"[verify] WARN: {quality} missing")

    print("[verify] RESULT:", "OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
