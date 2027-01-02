"""M2 C 侧四引擎对比、放大对账门禁、沙箱清理与报告表格渲染单测。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipeline import m2
from scripts import c_m2_benchmark as bench


def _write_synthetic_lightning_csv(csv_path: Path) -> tuple[int, int]:
    """构造跨 3 个日期分区、含多事件同格叠加与域外点（in_grid=0）的微型合成落雷 CSV。"""
    rows = [
        # Day 1: 2026-06-01, frame 0 (00:00..00:15) 同格 (2, 3) 两次正负回击 -> cnt=2, max_abs=48.6
        ("2026-06-01 00:01:12.345", 109.10, 32.30, 100000.0, 40000.0, 15.2, "单次回击", 2, 3, 2 * 10 + 3, 1),
        ("2026-06-01 00:14:59.999", 109.10, 32.30, 100000.0, 40000.0, -48.6, "单次回击", 2, 3, 2 * 10 + 3, 1),
        # Day 1: frame 1 (00:15..00:30) 边界整点 + 域外事件 (in_grid=0 应被过滤)
        ("2026-06-01 00:15:00.000", 109.20, 32.40, 110000.0, 50000.0, -7.4, "单次回击", 5, 6, 5 * 10 + 6, 1),
        ("2026-06-01 03:20:00.100", 108.00, 34.00, 50000.0, 150000.0, 99.9, "单次回击", 12, 15, 199, 0),
        # Day 2: 2026-06-02（无毫秒格式兼容测试）
        ("2026-06-02 12:45:00", 109.35, 32.55, 125000.0, 65000.0, 63.5, "首次回击", 4, 8, 4 * 10 + 8, 1),
        ("2026-06-02 12:50:30.250", 109.35, 32.55, 125000.0, 65000.0, -21.0, "继后回击", 4, 8, 4 * 10 + 8, 1),
        ("2026-06-02 23:59:59.900", 109.50, 32.80, 140000.0, 90000.0, -11.3, "单次回击", 0, 9, 9, 1),
        # Day 3: 2026-06-03
        ("2026-06-03 08:30:10.005", 109.40, 32.60, 130000.0, 70000.0, 31.8, "单次回击", 7, 1, 7 * 10 + 1, 1),
        ("2026-06-03 18:05:44.800", 109.90, 33.90, 190000.0, 160000.0, -88.0, "单次回击", 99, 99, 9999, 0),
    ]
    df = pd.DataFrame(
        rows,
        columns=["time", "lon", "lat", "x_m", "y_m", "current_ka", "stroke_type", "row", "col", "cell_id", "in_grid"],
    )
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    return len(rows), int((df["in_grid"] == 1).sum())


def test_four_engines_consistency_2x_scaling_and_sandbox_cleanup(tmp_path: Path) -> None:
    raw_csv = tmp_path / "raw" / "synthetic_lightning.csv"
    total_rows, in_grid_rows = _write_synthetic_lightning_csv(raw_csv)
    assert total_rows == 9 and in_grid_rows == 7

    runtime_dir = tmp_path / "results" / "runtime"
    out_json = tmp_path / "results" / "handoff_c_perf.json"

    payload = bench.run_benchmark(
        threads=2,
        repeats=2,
        warmup=1,
        scales=[2],
        raw_csv=raw_csv,
        events_dir=tmp_path / "nonexistent_events",
        runtime_dir=runtime_dir,
        output_path=out_json,
        refresh_reports=False,
        report_version="202606-v2",
        origin_str="2026-06-01 00:00:00",
        total_frames=288,  # 3 days × 96 frames
        rows=8,
        cols=10,
    )

    # 1) 沙箱自动清理：results/runtime/m2_bench_* 必须为空
    leftover = list(runtime_dir.glob("m2_bench_*"))
    assert leftover == [], f"存在残留压测沙箱目录: {leftover}"
    assert payload["sandbox"]["cleaned"] is True
    assert out_json.is_file()

    # 2) 四引擎逐帧逐格一致性核验
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["all_ok"] is True
    assert saved["inputs_1x"]["total_rows"] == total_rows
    assert saved["inputs_1x"]["in_grid_rows"] == in_grid_rows
    assert saved["inputs_1x"]["parquet_partitions"] == 3
    engine_names = [e["engine"] for e in saved["engines_1x"]]
    assert engine_names == ["pandas_csv_gz", "pandas_parquet", "duckdb_parquet", "polars_parquet"]
    for eng in saved["engines_1x"]:
        assert len(eng["runs_ms"]) == 2
        assert eng["median_ms"] >= 0.0
        assert eng["reconciliation"]["passed"] is True
        assert eng["reconciliation"]["in_grid_sum"] == in_grid_rows
        assert eng["reconciliation"]["counts_exact_match"] is True
        assert eng["reconciliation"]["max_abs_ka_max_diff"] <= 1e-5

    # 3) 2× 放大对账门禁核验
    assert len(saved["scaled_stress"]) == 1
    sc2 = saved["scaled_stress"][0]
    assert sc2["scale"] == 2
    assert sc2["total_rows"] == 2 * total_rows
    assert sc2["in_grid_rows"] == 2 * in_grid_rows
    assert sc2["reconciliation_passed"] is True
    assert sc2["sandbox_cleaned"] is True
    assert sc2["duckdb_parquet"]["reconciliation"]["in_grid_sum"] == 2 * in_grid_rows
    assert sc2["polars_parquet"]["reconciliation"]["in_grid_sum"] == 2 * in_grid_rows


def test_reconciliation_gate_rejects_corrupted_grid() -> None:
    ref_counts = np.zeros((4, 3, 3), dtype=np.int64)
    ref_max = np.zeros((4, 3, 3), dtype=np.float32)
    ref_counts[1, 2, 2] = 3
    ref_max[1, 2, 2] = 42.5

    bad_counts = ref_counts.copy()
    bad_counts[1, 2, 2] = 2
    bad_counts[0, 0, 0] = 1  # 总和相同但逐格错位，也必须拦截
    with pytest.raises(RuntimeError, match="逐帧逐格对账门禁失败"):
        bench._verify_grid_reconciliation(
            "corrupted_counts",
            bad_counts,
            ref_max,
            ref_counts,
            ref_max,
            scale=1,
            expected_in_grid_sum=3,
        )

    bad_max = ref_max.copy()
    bad_max[1, 2, 2] = 42.51  # 超出 1e-5 容差
    with pytest.raises(RuntimeError, match="逐帧逐格对账门禁失败"):
        bench._verify_grid_reconciliation(
            "corrupted_max_abs",
            ref_counts,
            bad_max,
            ref_counts,
            ref_max,
            scale=1,
            expected_in_grid_sum=3,
        )


def test_sandbox_cleanup_even_on_failure(tmp_path: Path) -> None:
    raw_csv = tmp_path / "raw" / "synthetic.csv"
    _write_synthetic_lightning_csv(raw_csv)
    runtime_dir = tmp_path / "runtime"

    with pytest.raises(RuntimeError, match="1x CSV 行数对账失败"):
        bench.run_benchmark(
            threads=2,
            repeats=1,
            warmup=0,
            scales=[],
            raw_csv=raw_csv,
            runtime_dir=runtime_dir,
            output_path=tmp_path / "out.json",
            total_frames=288,
            rows=8,
            cols=10,
            expected_total_rows=999999,
        )
    assert list(runtime_dir.glob("m2_bench_*")) == []


def test_write_m2_reports_renders_markdown_tables(tmp_path: Path) -> None:
    raw_csv = tmp_path / "raw" / "synthetic.csv"
    _write_synthetic_lightning_csv(raw_csv)
    res_dir = tmp_path / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    # 写入 A 侧微批交接 JSON
    a_payload = {
        "date": "2026-06-15",
        "ok": True,
        "source": "local CSV event-time simulation",
        "in_grid_events": 12076,
        "minute_batches": 566,
        "windows": 96,
        "cells_checked": 443040,
        "watermark_minutes": 15,
        "count_and_max_abs_ka_mismatches": 0,
        "late_dropped": 1,
        "duplicates_dropped": 1,
        "flushed": True,
        "kafka_flink_verified": False,
    }
    (res_dir / "handoff_a_microbatch.json").write_text(
        json.dumps(a_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 运行微型压测生成 handoff_c_perf.json 并触发 write_m2_reports
    bench.run_benchmark(
        threads=2,
        repeats=2,
        warmup=0,
        scales=[2],
        raw_csv=raw_csv,
        events_dir=tmp_path / "missing_events",
        runtime_dir=res_dir / "runtime",
        output_path=res_dir / "handoff_c_perf.json",
        refresh_reports=False,
        report_version="202606-v2",
        total_frames=288,
        rows=8,
        cols=10,
    )
    report_info = m2.write_m2_reports(
        version="202606-v2",
        results_dir=res_dir,
        artifacts_dir=tmp_path / "artifacts",
    )

    bigdata_md = Path(report_info["bigdata_perf"]).read_text(encoding="utf-8")
    lineage_md = Path(report_info["lineage"]).read_text(encoding="utf-8")

    # 版本号与脱敏口径核验
    assert "`202606-v2`" in bigdata_md
    assert "某地区电网 10 kV 线路脱敏样本（2026）" in bigdata_md
    assert "`202606-v2`" in lineage_md
    assert "某地区电网 10 kV 线路脱敏样本（2026）" in lineage_md

    # C 侧四引擎表与放大压测表核验
    for eng in ("`pandas_csv_gz`", "`pandas_parquet`", "`duckdb_parquet`", "`polars_parquet`"):
        assert eng in bigdata_md
    assert "### 3.1 压测软硬件与线程固定环境" in bigdata_md
    assert "### 3.2 四引擎 15 min 格点场" in bigdata_md
    assert "### 3.3 10× / 50× 隔离沙箱放大建表与重聚合压测对比" in bigdata_md
    assert "| **2×** |" in bigdata_md

    # A 侧 06-15 微批与未做 Kafka/Flink 生产集群验证声明核验
    assert "12,076" in bigdata_md
    assert "566" in bigdata_md
    assert "96" in bigdata_md
    assert "15 min" in bigdata_md
    assert "未做生产级 Kafka / Flink 分布式集群验证" in bigdata_md


def test_cli_main_with_refresh_reports(tmp_path: Path) -> None:
    raw_csv = tmp_path / "raw" / "synthetic.csv"
    _write_synthetic_lightning_csv(raw_csv)
    res_dir = tmp_path / "results"
    runtime_dir = res_dir / "runtime"
    out_json = res_dir / "handoff_c_perf.json"

    rc = bench.main(
        [
            "--threads",
            "2",
            "--repeats",
            "2",
            "--warmup",
            "1",
            "--scales",
            "2",
            "--raw-csv",
            str(raw_csv),
            "--events-dir",
            str(tmp_path / "no_events"),
            "--runtime-dir",
            str(runtime_dir),
            "--output",
            str(out_json),
            "--total-frames",
            "288",
            "--rows",
            "8",
            "--cols",
            "10",
            "--refresh-reports",
        ]
    )
    assert rc == 0
    assert out_json.is_file()
    assert (res_dir / "bigdata_perf.md").is_file()
    assert (res_dir / "lineage.md").is_file()
    assert list(runtime_dir.glob("m2_bench_*")) == []

