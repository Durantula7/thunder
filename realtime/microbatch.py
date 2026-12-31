"""Event-time microbatch vs an independent 15-minute batch on the course CSV."""
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
import json
import os
import csv

ROOT = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get("THUNDER_RAW_DATA_DIR", ROOT / "02_原始数据"))
DAY = "2026-06-15"
START = datetime.fromisoformat(DAY)
WINDOW = timedelta(minutes=15)


def compare():
    batches = defaultdict(list)
    reference = {}
    with (RAW / "lightning_points_202606.csv").open(encoding="utf-8-sig", newline="") as source:
        for n, r in enumerate(csv.DictReader(source), 1):
            if not r["time"].startswith(DAY) or r["in_grid"] != "1":
                continue
            ts = datetime.fromisoformat(r["time"])
            cell, magnitude = int(r["cell_id"]), abs(float(r["current_ka"]))
            batches[ts.replace(second=0, microsecond=0)].append((n, ts, cell, magnitude))
            key = (ts.hour * 4 + ts.minute // 15, cell)
            count, maximum = reference.get(key, (0, 0))
            reference[key] = (count+1, max(maximum, magnitude))

    pending, closed, seen = {}, {}, set()
    watermark = START
    late, duplicate = [], []
    def ingest(evt):
        eid, ts, cell, strength = evt
        slot = (ts - START) // WINDOW
        if START + (slot+1) * WINDOW <= watermark:
            late.append(eid)
            return
        if eid in seen:
            duplicate.append(eid)
            return
        seen.add(eid)
        key=slot,cell
        count, peak = pending.get(key, (0, 0))
        pending[key] = count+1, max(peak, strength)
    def close():
        for key in list(pending):
            if START + WINDOW*(key[0]+1) <= watermark:
                closed[key] = pending.pop(key)

    for minute in sorted(batches):
        batch=batches[minute]
        for event in batch:
            ingest(event)
        if minute == min(batches):
            ingest(batch[0])
        watermark=max(r[1] for r in batch)-WINDOW
        close()
        if not late and watermark>=START+WINDOW:
            ingest(("late-probe",START+timedelta(minutes=1),0,1.0))

    watermark=START+timedelta(days=1)
    close()
    diffs=sum(reference.get((slot,c),(0,0))!=closed.get((slot,c),(0,0)) for slot in range(96) for c in range(4615))
    passed=diffs==0 and not pending and late==["late-probe"] and len(duplicate)==1
    return dict(date=DAY,ok=passed,source="local CSV event-time simulation",in_grid_events=len(seen),
                minute_batches=len(batches),windows=96,cells_checked=96*4615,watermark_minutes=15,
                count_and_max_abs_ka_mismatches=diffs,late_dropped=len(late),duplicates_dropped=len(duplicate),
                flushed=True,kafka_flink_verified=False)


if __name__=="__main__":
    report=compare()
    print(json.dumps(report,indent=2))
    out=ROOT/"results/handoff_a_microbatch.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    if not report["ok"]:
        raise SystemExit("微批对账失败")
