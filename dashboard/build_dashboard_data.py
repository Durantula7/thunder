"""Offline one-day snapshot from course CSV or C's versioned service. No predicted values are synthesized."""
import argparse
import csv
import json
import os
import re
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

BASE = Path(__file__).resolve().parent
DATA = Path(os.getenv("THUNDER_RAW_DATA_DIR", BASE.parent / "02_原始数据"))


def rows(stem):
    with (DATA / (stem + ".csv")).open(encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


def validate_day(day):
    if not re.fullmatch(r"2026-06-(0[1-9]|[12][0-9]|30)", day):
        raise ValueError("日期应在课程数据 2026 年 6 月内")
    return day


def projection():
    grid = {int(g["cell_id"]):complex(float(g["cx_m"]), float(g["cy_m"])) for g in rows("grid_2km")}
    east, north = (grid[70] - grid[0])/70, (grid[4544] - grid[0])/64

    def project(row):
        cell = int(row["cell_id"])
        offset = complex(float(row["x_m"]),float(row["y_m"])) - grid[cell]
        def shift(axis):
            return max(-.5, min(.5, (offset / axis).real))
        return dict(cell_id=cell, x=round(cell % 71 + shift(east), 5), y=round(cell // 71 + shift(north), 5))
    return project


def local_snapshot(day):
    validate_day(day)
    project = projection()
    towers = {}
    for t in rows("towers"):
        towers.setdefault(t["line_id"], []).append(dict(tower_id=t["tower_id"],path_m=float(t["path_m"]),**project(t)))
    lines = [dict(line_id=k,tower_count=len(v),towers=sorted(v,key=lambda r:(r["path_m"],r["tower_id"])))
             for k,v in sorted(towers.items())]
    points = []
    for n,r in enumerate(rows("lightning_points_202606"), 1):
        if r["in_grid"] == '1' and r["time"][:10] == day:
            points.append(dict(event_id=f"lightning_points_202606.csv:{n}",time=r["time"].replace(" ","T"),
                               current_ka=float(r["current_ka"]),**project(r)))
    points.sort(key=lambda x:x['time'])
    meta = dict(shape=[65,71],lines=lines,products=[],version="csv-local",features=[],
                planner="unavailable",replay_available=False)
    return dict(date=day,meta=meta,points=points,snapshots={})


def api_snapshot(url,day):
    validate_day(day)
    base=url.rstrip("/")+"/api/"
    def get(endpoint,**query):
        with urlopen(base+endpoint+"?"+urlencode(query),timeout=30) as resp:
            return json.load(resp)
    meta=get("meta")
    version=meta["version"]
    def fetch(path,**query):
        data=get(path,expected_version=version,**query)
        if data["version"]!=version:
            raise ValueError("数据切版，停止本次导出")
        return data
    meta["products"]=[p for p in meta["products"] if p["date"]==day]
    pts=[]
    offset=0
    while offset is not None:
        page=fetch("observations/events",start=day+"T00:00:00",
                   end=str(date.fromisoformat(day)+timedelta(days=1))+"T00:00:00",offset=offset,limit=500)
        pts.extend(page["items"])
        nxt=page["next_offset"]
        if nxt is not None and nxt<=offset:
            raise ValueError("分页没有推进")
        offset=nxt
    shots={}
    for p in meta["products"]:
        for frame in p["frame_ids"]:
            tm=f"{day}T{frame%96//4:02d}:{frame%4*15:02d}:00"
            for h in range(len(p["thresholds"])):
                data=fetch("frame",time=tm,product=p["product"],head=h,points=0)
                forecast=data.get("forecast")
                if not forecast or len(forecast["prob"])!=4615 or data["frame_id"]!=frame:
                    raise ValueError("发布帧不完整")
                shots[f"{frame%96}-{p['product']}-{h}"]={k:data[k] for k in ["forecast","lines","kpi"]}
    return dict(meta=meta,date=day,points=pts,snapshots=shots)


def export(snapshot):
    dst=BASE/"local/snapshot.js"
    dst.parent.mkdir(exist_ok=True)
    tmp=dst.with_suffix(".tmp")
    tmp.write_text("window.THUNDER_SNAPSHOT="+json.dumps(snapshot,ensure_ascii=False,
                   allow_nan=False,separators=(',',':'))+";\n",encoding="utf8")
    tmp.replace(dst)
    print(snapshot["date"],len(snapshot["points"]),"events,",len(snapshot["snapshots"]),"predictions",dst)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--date",default="2026-06-15")
    parser.add_argument("--api",help="C 服务根地址；不传时从原始 CSV 生成仅实况快照")
    args=parser.parse_args()
    export(api_snapshot(args.api,args.date) if args.api else local_snapshot(args.date))
