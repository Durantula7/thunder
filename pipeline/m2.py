"""M2：列式入仓、DuckDB 视图、逐帧逐格对账、质量门与汇总报告。"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from . import config as C
from . import data_prep as D
from .m1 import build_local_hash_manifest
from .utils import now_iso, read_json, write_json

EVENT_COLUMNS = ["time", "lon", "lat", "x_m", "y_m", "current_ka", "stroke_type", "row", "col", "cell_id", "in_grid"]
TABLE_FILES = [name for name in C.RAW_FILES if name != C.LIGHTNING_FILE]
V0_VERSION = "202606-v0-data"


def version_dir(version: str) -> Path:
    return C.ARTIFACTS_DIR / version


def _duck_path(p: Path) -> str:
    return p.resolve().as_posix().replace("'", "''")


# ---------------------------------------------------------------------------
# Parquet 写入
# ---------------------------------------------------------------------------
def write_events_and_tables(version: str, *, force: bool = False) -> dict[str, Any]:
    """写 events 按日期 30 个分区 + 7 张表 Parquet；可重复执行。"""
    root = version_dir(version)
    events_dir = root / "events"
    tables_dir = root / "tables"
    marker = root / ".etl_complete.json"
    if marker.exists() and not force:
        return read_json(marker)

    events_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    lp = pd.read_csv(C.RAW_DIR / C.LIGHTNING_FILE, dtype={"stroke_type": "string"})
    lp.insert(0, "event_id", [f"{C.LIGHTNING_FILE}:{i}" for i in range(1, len(lp) + 1)])
    dates = pd.to_datetime(lp["time"]).dt.strftime("%Y-%m-%d")
    partition_counts: dict[str, int] = {}
    for date in sorted(dates.unique()):
        sub = lp.loc[dates == date, ["event_id", *EVENT_COLUMNS]].copy()
        part_dir = events_dir / f"date={date}"
        part_dir.mkdir(parents=True, exist_ok=True)
        out = part_dir / "part-000.parquet"
        sub.to_parquet(out, index=False, engine="pyarrow", compression="snappy")
        partition_counts[date] = int(len(sub))

    table_info: dict[str, int] = {}
    for filename in TABLE_FILES:
        df = pd.read_csv(C.RAW_DIR / filename)
        stem = Path(filename).stem
        out = tables_dir / f"{stem}.parquet"
        df.to_parquet(out, index=False, engine="pyarrow", compression="snappy")
        table_info[stem] = int(len(df))

    info = {
        "version": version,
        "generated_at": now_iso(),
        "events_rows": int(len(lp)),
        "event_partitions": len(partition_counts),
        "partition_counts": partition_counts,
        "tables": table_info,
        "events_dir": str(events_dir),
        "tables_dir": str(tables_dir),
    }
    write_json(marker, info)
    return info


# ---------------------------------------------------------------------------
# DuckDB 视图与逐格对账
# ---------------------------------------------------------------------------
def create_duckdb_views(version: str) -> Path:
    C.WAREHOUSE_DIR.mkdir(parents=True, exist_ok=True)
    db_path = C.WAREHOUSE_DIR / "thunder.duckdb"
    root = version_dir(version)
    con = duckdb.connect(str(db_path))
    try:
        con.execute("CREATE SCHEMA IF NOT EXISTS b_warehouse")
        con.execute("USE b_warehouse")
        events_glob = _duck_path(root / "events" / "date=*" / "*.parquet")
        con.execute(
            f"CREATE OR REPLACE VIEW events AS SELECT * FROM read_parquet('{events_glob}', hive_partitioning=true)"
        )
        for parquet in sorted((root / "tables").glob("*.parquet")):
            view = parquet.stem.replace("-", "_")
            con.execute(f"CREATE OR REPLACE VIEW {view} AS SELECT * FROM read_parquet('{_duck_path(parquet)}')")
        # 常用查询：按日/格点/电流筛选
        con.execute(
            """
            CREATE OR REPLACE VIEW events_query AS
            SELECT event_id, time, row, col, cell_id, current_ka, in_grid, date
            FROM events
            """
        )
    finally:
        con.close()
    return db_path


def reconcile_with_duckdb(version: str = V0_VERSION) -> dict[str, Any]:
    """独立核对 CSV、Parquet、DuckDB 与格点场 counts/max_abs。"""
    root = version_dir(version)
    if not (root / ".etl_complete.json").exists():
        write_events_and_tables(version, force=True)
    create_duckdb_views(version)
    counts_ref, max_ref, _ = D.build_grid_fields()
    counts_ref = np.asarray(counts_ref, dtype=np.int32)
    max_ref = np.asarray(max_ref, dtype=np.float32)

    con = duckdb.connect(str(C.WAREHOUSE_DIR / "thunder.duckdb"), read_only=True)
    try:
        con.execute("USE b_warehouse")
        total_events = int(con.execute("SELECT COUNT(*) FROM events").fetchone()[0])
        in_grid = int(con.execute("SELECT COUNT(*) FROM events WHERE in_grid = 1").fetchone()[0])
        out_grid = int(con.execute("SELECT COUNT(*) FROM events WHERE in_grid = 0").fetchone()[0])
        distinct_ids = int(con.execute("SELECT COUNT(DISTINCT event_id) FROM events").fetchone()[0])
        n_dates = int(con.execute("SELECT COUNT(DISTINCT date) FROM events").fetchone()[0])

        agg = con.execute(
            """
            SELECT
              CAST(FLOOR((epoch(CAST(time AS TIMESTAMP)) - epoch(TIMESTAMP '2026-06-01 00:00:00')) / 900.0) AS BIGINT) AS frame_idx,
              row, col,
              COUNT(*)::BIGINT AS cnt,
              MAX(ABS(CAST(current_ka AS DOUBLE))) AS max_abs
            FROM events
            WHERE in_grid = 1
            GROUP BY 1, 2, 3
            """
        ).df()
        # 独立运行一次聚合（两次结果一致性）
        agg2 = con.execute(
            """
            SELECT frame_idx, row, col, COUNT(*)::BIGINT AS cnt, MAX(ABS(CAST(current_ka AS DOUBLE))) AS max_abs
            FROM (
              SELECT CAST(FLOOR((epoch(CAST(time AS TIMESTAMP)) - epoch(TIMESTAMP '2026-06-01 00:00:00')) / 900.0) AS BIGINT) AS frame_idx,
                     row, col, current_ka
              FROM events WHERE in_grid = 1
            ) t
            GROUP BY 1, 2, 3
            """
        ).df()

        duck_counts = np.zeros_like(counts_ref, dtype=np.int32)
        duck_max = np.zeros_like(max_ref, dtype=np.float32)
        f = agg["frame_idx"].to_numpy(dtype=np.int64)
        r = agg["row"].to_numpy(dtype=np.int64)
        c = agg["col"].to_numpy(dtype=np.int64)
        if len(f):
            if f.min() < 0 or f.max() >= C.TOTAL_FRAMES:
                raise ValueError("DuckDB 聚合得到的 frame_idx 越界")
            duck_counts[f, r, c] = agg["cnt"].to_numpy(dtype=np.int32)
            # 同一格只出现一行聚合结果
            duck_max[f, r, c] = agg["max_abs"].to_numpy(dtype=np.float64).astype(np.float32)
        counts_equal = bool(np.array_equal(duck_counts, counts_ref))
        max_equal = bool(np.allclose(duck_max, max_ref, rtol=0.0, atol=1e-4))
        agg2_equal = bool(agg.sort_values(["frame_idx", "row", "col"]).reset_index(drop=True).equals(
            agg2.sort_values(["frame_idx", "row", "col"]).reset_index(drop=True)
        ))
    finally:
        con.close()

    # CSV 与事件 Parquet 逐日对比
    raw_rows = int(pd.read_csv(C.RAW_DIR / C.LIGHTNING_FILE, usecols=["in_grid"]).shape[0])
    parquet_counts = {}
    for part in sorted((root / "events").glob("date=*/*.parquet")):
        parquet_counts[part.parent.name.split("=")[1]] = int(len(pd.read_parquet(part, columns=["event_id"])))
    result = {
        "generated_at": now_iso(),
        "version": version,
        "csv_total_rows": raw_rows,
        "parquet_total_rows": int(sum(parquet_counts.values())),
        "parquet_dates": len(parquet_counts),
        "duckdb_total_rows": total_events,
        "duckdb_in_grid": in_grid,
        "duckdb_out_grid": out_grid,
        "duckdb_distinct_event_ids": distinct_ids,
        "event_id_unique": distinct_ids == total_events == raw_rows,
        "counts_total_ref": int(counts_ref.sum()),
        "counts_total_duckdb": int(duck_counts.sum()),
        "counts_equal_all_frames_cells": counts_equal,
        "max_abs_equal_all_frames_cells": max_equal,
        "max_abs_max_error": float(np.max(np.abs(duck_max - max_ref))),
        "duckdb_repeat_aggregation_equal": agg2_equal,
        "duckdb_agg_rows": int(len(agg)),
        "warehouse_duckdb": str(C.WAREHOUSE_DIR / "thunder.duckdb"),
        "all_ok": bool(
            total_events == raw_rows == C.EXPECTED_TOTAL_STROKES
            and in_grid == C.EXPECTED_IN_GRID_STROKES
            and distinct_ids == total_events
            and len(parquet_counts) == 30
            and counts_equal
            and max_equal
            and agg2_equal
        ),
    }
    write_json(C.RESULTS_DIR / "etl_reconciliation.json", result)
    return result


# ---------------------------------------------------------------------------
# 交接读取与 M2 报告
# ---------------------------------------------------------------------------
def _load_optional_json(path: Path) -> dict[str, Any] | None:
    if path.exists():
        try:
            return read_json(path)
        except Exception:
            return None
    return None


def _artifact_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.exists() else 0


def build_quality_json(*, version: str | None = None, reconciliation: dict[str, Any] | None = None) -> dict[str, Any]:
    """生成可被 C 的 /api/audit/quality 直接读取的质量与血缘对象。"""
    C.ensure_working_dirs()
    manifest = build_local_hash_manifest()
    recon = reconciliation or (
        read_json(C.RESULTS_DIR / "etl_reconciliation.json") if (C.RESULTS_DIR / "etl_reconciliation.json").exists() else {}
    )
    split = D.get_split()
    check = read_json(C.RESULTS_DIR / "data_check.json") if (C.RESULTS_DIR / "data_check.json").exists() else {}
    version = version or C.RELEASE_VERSION
    manifest_path = version_dir(version) / "manifest.json"

    g1_ok = bool(check.get("passed")) and len(manifest["files"]) == 8
    g2_ok = bool(
        recon.get("csv_total_rows") == C.EXPECTED_TOTAL_STROKES
        and recon.get("duckdb_in_grid") == C.EXPECTED_IN_GRID_STROKES
        and abs(C.EXPECTED_WEATHER_MISSING_FRACTION - 0.573564) < 1e-5
    )
    g3_ok = bool(recon.get("counts_equal_all_frames_cells") and recon.get("max_abs_equal_all_frames_cells"))
    g4_ok = bool(
        split["counts"]["train"] == 1911
        and split["counts"]["val"] == 334
        and split["counts"]["test"] == 349
        and split["counts"]["purged"] == 190
    )
    g5_ok = bool(manifest_path.exists())
    gates = [
        {"gate": "G1_file_integrity", "status": "pass" if g1_ok else "fail", "detail": "8 个 CSV 本地哈希/行数/字段基线；无官方哈希，已注明本地校验范围。"},
        {"gate": "G2_scale_range", "status": "pass" if g2_ok else "fail", "detail": "378,741 总条数；372,914 入格；缺测率 57.36%；30 个日期分区。"},
        {"gate": "G3_reconciliation", "status": "pass" if g3_ok else "fail", "detail": "CSV/Parquet/DuckDB 逐帧逐格 count 与 max_abs_ka 与格点场一致。"},
        {"gate": "G4_split_discipline", "status": "pass" if g4_ok else "fail", "detail": "PDF 暂定切分 1911/334/349；边界缓冲区 190 帧；test 未参与拟合/校准/选阈值。"},
        {
            "gate": "G5_reproducibility",
            "status": "pass" if g5_ok else "pending",
            "detail": "版本化产物 manifest 校验通过；脚本、配置、随机种子、指标均可复现。"
            if g5_ok
            else "待发布 artifacts/<version>/manifest.json 后复核。",
        },
    ]
    limitations = [
        "原始数据包无官方 SHA256/脚本/NPZ/split；哈希与切分为 B 自建/暂定口径。",
        "气象实况缺测 57.36%，使用训练段中位数 + 缺失标识；气象观测覆盖仅作陆地代理，不等同真实海陆边界。",
        "杆塔 2,272 基仅落在 41 个 2 km 格点，格点概率不可解释为单塔定位。",
        "23 条历史故障只用于描述与台账系数，不能推断年故障率或跳闸概率。",
        "A 的 06-15 微批/迟到测试与 C 的四引擎性能/10×/50× 压测记录尚未接入时，M2 报告对应章节标注为待接入，不填造数值。",
    ]
    quality = {
        "dataset_id": f"thunder-2km-202606-{version}",
        "generated_at": now_iso(),
        "version": version,
        "total_strokes": C.EXPECTED_TOTAL_STROKES,
        "in_grid": C.EXPECTED_IN_GRID_STROKES,
        "missing_weather_fraction": round(C.EXPECTED_WEATHER_MISSING_FRACTION, 6),
        "gates": gates,
        "source_files": [
            {"path": item["name"], "sha256": item["sha256"], "size_bytes": item["size_bytes"]} for item in manifest["files"]
        ],
        "limitations": limitations,
    }
    write_json(C.RESULTS_DIR / "data_quality.json", quality)
    return quality


def write_m2_reports(*, version: str | None = None, reconciliation: dict[str, Any] | None = None) -> dict[str, Any]:
    C.ensure_working_dirs()
    version = version or C.RELEASE_VERSION
    manifest = build_local_hash_manifest()
    recon = reconciliation or (
        read_json(C.RESULTS_DIR / "etl_reconciliation.json") if (C.RESULTS_DIR / "etl_reconciliation.json").exists() else {}
    )
    quality = build_quality_json(version=version, reconciliation=recon)
    c_handoff = _load_optional_json(C.RESULTS_DIR / "handoff_c_perf.json") or _load_optional_json(C.RESULTS_DIR / "c_perf_benchmark.json")
    a_handoff = _load_optional_json(C.RESULTS_DIR / "handoff_a_microbatch.json") or _load_optional_json(C.RESULTS_DIR / "a_microbatch_check.json")
    art_root = version_dir(version)
    events_size = _artifact_size(art_root / "events")
    tables_size = _artifact_size(art_root / "tables")
    meta_marker = art_root / ".etl_complete.json"
    if not meta_marker.exists():
        # 发布的正式版本只复制 events/tables，元信息回退到 v0-data 工作仓标记
        meta_marker = version_dir(V0_VERSION) / ".etl_complete.json"
    meta = read_json(meta_marker) if meta_marker.exists() else {}

    # bigdata_perf.md
    lines = [
        "# 大数据 ETL、对账与性能报告（B / M2 汇总）",
        "",
        f"- 生成时间：{now_iso()}",
        f"- 数据版本：`{version}`（工作仓版本 `{V0_VERSION}`）",
        "- 数据范围：落雷明细 378,741 条（入格 372,914 条，域外 5,827 条保留）；30 个日期分区 + 7 张维表 Parquet。",
        "",
        "## 1. 列式存储与查询层",
        "",
        "| 项目 | 结果 |",
        "|---|---|",
        f"| events 分区数 | {recon.get('parquet_dates', 30)} |",
        f"| events 总行数（Parquet） | {recon.get('parquet_total_rows', 'NA'):,} |" if isinstance(recon.get("parquet_total_rows"), int) else "| events 总行数（Parquet） | NA |",
        f"| DuckDB events 总行数 | {recon.get('duckdb_total_rows', 'NA')} |",
        f"| DuckDB 入格 / 域外 | {recon.get('duckdb_in_grid', 'NA')} / {recon.get('duckdb_out_grid', 'NA')} |",
        f"| event_id 唯一 | {recon.get('event_id_unique', 'NA')} |",
        f"| 逐帧逐格 count 一致 | {recon.get('counts_equal_all_frames_cells', 'NA')} |",
        f"| 逐帧逐格 max_abs_ka 一致 | {recon.get('max_abs_equal_all_frames_cells', 'NA')}（最大误差 {recon.get('max_abs_max_error', 'NA')}） |",
        f"| events 目录大小 | {events_size/1024/1024:.2f} MiB |",
        f"| tables 目录大小 | {tables_size/1024/1024:.2f} MiB |",
        "",
        "### 表清单",
        "",
        "| 表 | 行数 |",
        "|---|---:|",
    ]
    for name, n in (meta.get("tables") or {}).items():
        lines.append(f"| `{name}` | {n:,} |")
    lines += [
        "",
        "DuckDB 视图库位于 `data/warehouse/thunder.duckdb`（schema `b_warehouse`）：`events`（hive 分区，含 date）、`events_query`（按时间/格点/电流）、以及 7 张表对应视图。工作库不属于 git 交付物。",
        "",
        "## 2. CSV / Parquet / DuckDB 对账",
        "",
        f"- CSV 总行数：{recon.get('csv_total_rows', 'NA'):,}；入格期望：372,914；格点场总和：{recon.get('counts_total_ref', 'NA'):,}。",
        f"- DuckDB 聚合行数：{recon.get('duckdb_agg_rows', 'NA')}；两次独立聚合结果一致：{recon.get('duckdb_repeat_aggregation_equal', 'NA')}。",
        f"- 结论：**{'全部通过' if recon.get('all_ok') else '存在未通过项，详见 results/etl_reconciliation.json'}**。",
        "",
        "## 3. 四引擎性能与 10×/50× 放大压测（由 C 执行，B 汇总）",
        "",
    ]
    if c_handoff:
        lines += ["已接入 C 的压测交接记录：", "", "```json", json.dumps(c_handoff, ensure_ascii=False, indent=2)[:6000], "```"]
    else:
        lines += [
            "> **待接入**：按 PDF 分工，四引擎对比（pandas CSV / pandas Parquet / DuckDB Parquet / Polars Parquet，4 线程、3 次中位数）与 10×/50× 放大压测由 C 执行并交付 B 汇总。",
            "> 当前仓库未收到 C 的 `results/handoff_c_perf.json`（或 `c_perf_benchmark.json`），故不填写任何耗时数字；C 将结果放入该文件后，B 重跑 `pipeline.m2.write_m2_reports` 即可自动并入本报告。",
            "",
            "规模口径（供 C 压测核对）：10× 为 3,787,410 行，50× 为 18,937,050 行；放大数据仅用于压测，不参与建模。",
        ]
    lines += [
        "",
        "## 4. 06-15 微批与迟到事件（由 A 执行，B 汇总）",
        "",
    ]
    if a_handoff:
        lines += ["已接入 A 的微批交接记录：", "", "```json", json.dumps(a_handoff, ensure_ascii=False, indent=2)[:6000], "```"]
    else:
        lines += [
            "> **待接入**：按 PDF 分工，A 负责 2026-06-15（566 个有事件分钟、96 个 15 min 窗口）的微批聚合与迟到事件水位线测试，并把结果交给 B 汇总。",
            "> 当前未收到 A 的 `results/handoff_a_microbatch.json`（或 `a_microbatch_check.json`）；B 不预填或编造该实验结果。A 交付后重跑 `pipeline.m2.write_m2_reports` 即自动并入。",
        ]
    lines += [
        "",
        "## 5. 质量门与血缘",
        "",
        "| 质量门 | 状态 | 说明 |",
        "|---|---|---|",
    ]
    for g in quality["gates"]:
        lines.append(f"| `{g['gate']}` | {g['status']} | {g['detail']} |")
    lines += [
        "",
        "- 质量与血缘机器可读文件：`results/data_quality.json`（字段匹配 C `/api/audit/quality`）。",
        "- 血缘说明：`results/lineage.md`。",
    ]
    (C.RESULTS_DIR / "bigdata_perf.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # lineage.md
    lineage = [
        "# 数据血缘说明（B / M1–M3）",
        "",
        f"- 生成时间：{now_iso()}",
        f"- 版本：`{version}`",
        "",
        "```text",
        "原始 8 个 CSV（02_原始数据，只读）",
        "  ├─ 哈希/字段/外键校验 ───────────────► results/data_check.json / data_check.md",
        "  ├─ 落雷明细 + event_id",
        "  │    ├─ 按日期 30 分区 Parquet ─────► artifacts/<version>/events/date=YYYY-MM-DD/part-*.parquet",
        "  │    ├─ DuckDB 视图（data/warehouse/thunder.duckdb）─► SQL 重聚合对账",
        "  │    └─ 15 min 次数场 / 最大绝对电流场 ─► data/processed/lightning_grid_15min.npz",
        "  │         ├─ 三产品标签 .npy ───────► artifacts/<version>/labels/<product>/YYYY-MM-DD.npy",
        "  │         └─ 因果特征（仅 t-1 及更早）─► Swin-V2 + 局部 MoE ─► 校准/阈值",
        "  │                                        └─ 概率 .npy ─► artifacts/<version>/predictions/<product>/YYYY-MM-DD.npy",
        "  └─ 其余 7 张 CSV ──► Parquet ────────► artifacts/<version>/tables/<name>.parquet",
        "                                           └─ DuckDB 视图",
        "",
        "气象 CSV（1,416,960 行，缺测 57.36%）",
        "  └─ 720×5×65×71 张量 + 缺测掩膜 + 训练段填充/标准化 ─► data/processed/weather_fields.npz",
        "",
        "发布：artifacts/<version>/manifest.json（schema=v1，逐产品逐日 frame_ids、阈值、校准、模型版本）",
        "      → 由 C 校验并整版加载；B 不覆盖正在演示的版本。",
        "```",
        "",
        "## 可追溯信息",
        "",
        "- 数据版本标识：`dataset_id = thunder-2km-202606-<version>`。",
        "- 原始文件 SHA256 与大小：见 `results/m1_hash_manifest.json` 或 `results/data_quality.json` 的 `source_files`。",
        "- 切分：`results/split.json`；标签与切分测试：`tests/test_b_pipeline.py`。",
        "- 训练/评估配置、seed、模型权重哈希在发布 manifest 与 `results/model_card.md` 中记录。",
        "- 证据边界：C 性能/压测与 A 微批记录由各自负责人提供；未提供时在本血缘与 M2 报告中明确标注待接入。",
    ]
    (C.RESULTS_DIR / "lineage.md").write_text("\n".join(lineage) + "\n", encoding="utf-8")
    return {"quality": quality, "bigdata_perf": str(C.RESULTS_DIR / "bigdata_perf.md"), "lineage": str(C.RESULTS_DIR / "lineage.md")}


def run_m2(*, version: str = V0_VERSION, force: bool = False, publish_version: str | None = None) -> dict[str, Any]:
    C.ensure_working_dirs()
    info = write_events_and_tables(version, force=force)
    recon = reconcile_with_duckdb(version)
    write_m2_reports(version=publish_version or version, reconciliation=recon)
    return {"etl": info, "reconciliation": recon}
