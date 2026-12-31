"""Tiny, explicit synthetic releases. Never use these to validate actual forecasts."""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import numpy as np


def _write(con, path, query):
    path.parent.mkdir(parents=True, exist_ok=True)
    con.execute("COPY (" + query + ") TO ? (FORMAT PARQUET)", [str(path)])


def make_release(path: Path, version: str = "test-v1") -> Path:
    root = path / version
    root.mkdir(parents=True)
    with duckdb.connect() as con:
        con.execute("SET threads=1")
        tables = root / "tables"
        _write(
            con,
            tables / "grid_2km.parquet",
            """
            SELECT i cell_id, i//71 AS "row", i%71 col, (i%71)*2000 cx_m, (i//71)*2000 cy_m
            FROM range(4615) t(i)""",
        )
        con.execute("""
            CREATE TABLE lines AS
            SELECT printf('FDR-%02d', i) line_id, 10.0 voltage_kv, CASE WHEN i=5 THEN 295 ELSE 12 END tower_count,
                   100.0 network_length_km, CASE WHEN i=5 THEN 2 ELSE 0 END historical_fault_count,
                   '在运' status, i idx FROM range(1,11) t(i)""")
        _write(con, tables / "lines.parquet", "SELECT * FROM lines")
        _write(
            con,
            tables / "towers.parquet",
            """
            SELECT *, cell_id//71 grid_row, cell_id%71 grid_col, 1 in_grid, (cell_id%71)*2000 x_m,
                   (cell_id//71)*2000 y_m FROM (
                SELECT line_id, line_id||'-'||i AS tower_id, (i//2)*10.0 path_m, 10.0 voltage_kv,
                    CASE WHEN i%7=0 THEN NULL ELSE '在运' END status,
                    71*30+idx*6+(i%6) AS cell_id
                FROM lines, LATERAL range(tower_count) t(i))""",
        )
        _write(
            con,
            tables / "faults.parquet",
            """
            SELECT * FROM (VALUES ('FT-01','FDR-05','2025-12-01 00:00:00','巡视无异常',NULL,NULL,0.0),
             ('FT-02','FDR-05','2026-06-20 12:34:00','测试故障','接地',23.4,NULL))
             t(fault_id,line_id,fault_time,fault_type,measure_category,outage_duration_min,affected_users)""",
        )
        _write(
            con,
            tables / "weather_1h_2km.parquet",
            """
            SELECT '2026-06-15 12:00:00' AS "time", 30 AS "row", 30 col, 2160 cell_id,
              0.0 precip, NULL::DOUBLE temp, 80.12 rh, 1010.1 press, NULL::DOUBLE ws""",
        )
        _write(
            con,
            tables / "regulations_index.parquet",
            """
            SELECT printf('R%03d', i) reg_id,
              CASE WHEN i=4 THEN '10kV架空绝缘线路防雷技术规范' ELSE '测试规程' END title,
              CASE WHEN i=4 THEN 'Q/GDW 10813-2023' ELSE 'TEST-'||i END code,
              '测试' issuer, 2023 AS year, '测试主题' relevant_content, '合成索引' citation
            FROM range(1,9) t(i)""",
        )
        _write(
            con,
            tables / "measures_library.parquet",
            """
            SELECT printf('M%03d',i) measure_id, category, '教学样例 '||category AS measure_text,
              CASE WHEN i=6 THEN '35kV及以上' ELSE '10kV/35kV' END applicable_voltage,
              CASE WHEN i=4 THEN '规程' WHEN i=18 THEN '项目成果' ELSE '历史经验' END source_type,
              CASE WHEN i=4 THEN 'Q/GDW 10813-2023' ELSE '测试来源' END citation,
              CASE WHEN i=4 THEN 1 ELSE 2 END priority
            FROM (SELECT unnest(['防雷装置','防雷装置','接地','绝缘','绝缘','防雷装置','运维巡视',
                '运维巡视','防雷改造','监测','网架结构','通道治理','运维管理','运维管理','应急联动',
                '应急联动','防雷装置','评估']) category, unnest(range(1,19)) i)""",
        )
        for day in range(1, 31):
            date = f"2026-06-{day:02d}"
            _write(
                con,
                root / "events" / f"date={date}" / "part-000.parquet",
                f"""
                SELECT 'lightning_points_202606.csv:'||({(day - 1) * 12}+i) event_id,
                '{date} '||CASE WHEN i<=10 THEN '12:00:00.010' WHEN i=11 THEN '12:44:59.999'
                ELSE '12:45:00.000' END AS "time",
                30 AS "row", 30+i%6 col, 2160+i%6 cell_id, (30+i%6)*2000 x_m,
                60000 y_m, 0.0 lon, 0.0 lat, i-4.0 current_ka, '合成事件' stroke_type,
                CASE WHEN i=1 THEN 0 ELSE 1 END in_grid FROM range(1,13) t(i)""",
            )
    entries = []
    for day in (15, 28):
        for product, heads in (("near", 2), ("h1x24", 24), ("h3x8", 8)):
            date = f"2026-06-{day:02d}"
            frames = [(day - 1) * 96 + s for s in (range(96) if product == "near" else [51])]
            entries.append(
                {
                    "product": product,
                    "date": date,
                    "frame_ids": frames,
                    "model_version": f"fixture-{product}",
                    "calibration": "isotonic",
                    "thresholds": [0.1 + i / 1000 for i in range(heads)],
                }
            )
            probs = np.zeros((len(frames), heads, 65, 71), dtype=np.float32)
            probs[..., 30, 6:66] = np.arange(60) / 100 + 0.05 + (day - 15) * 0.001
            probs[:, :, 30, 30:36] += np.arange(heads)[None, :, None] / 100
            for folder, array in (("predictions", probs), ("labels", (probs > 0.4).astype("uint8"))):
                target = root / folder / product
                target.mkdir(parents=True, exist_ok=True)
                np.save(target / f"{date}.npy", array, allow_pickle=False)
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "schema": "v1",
                "version": version,
                "shape": [65, 71],
                "products": entries,
                "synthetic": True,
                "timezone": "Asia/Shanghai",
            }
        ),
        encoding="utf-8",
    )
    return root
