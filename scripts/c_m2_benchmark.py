"""C 侧 M2 四引擎性能对比与 10×/50× 隔离沙箱放大压测。

用法：
    python scripts/c_m2_benchmark.py [--threads 4] [--repeats 3] [--scales 10 50] [--refresh-reports] [--output results/handoff_c_perf.json]
"""

from __future__ import annotations

import argparse
import gzip
import os
import platform
import shutil
import statistics
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence


def _early_parse_threads(argv: Sequence[str], default: int = 4) -> int:
    for idx, token in enumerate(argv):
        if token == "--threads" and idx + 1 < len(argv):
            try:
                val = int(argv[idx + 1])
                if val > 0:
                    return val
            except ValueError:
                pass
        elif token.startswith("--threads="):
            try:
                val = int(token.split("=", 1)[1])
                if val > 0:
                    return val
            except ValueError:
                pass
    return default


# 必须在导入 polars / pyarrow 之前设置全局线程池上限环境变量
_INITIAL_THREADS = _early_parse_threads(sys.argv[1:], default=4)
os.environ["POLARS_MAX_THREADS"] = str(_INITIAL_THREADS)
os.environ["OMP_NUM_THREADS"] = str(_INITIAL_THREADS)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import duckdb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import polars as pl  # noqa: E402
import psutil  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline import config as C  # noqa: E402
from pipeline import m2  # noqa: E402
from pipeline.utils import now_iso, write_json  # noqa: E402

DATASET_LABEL = "某地区电网 10 kV 线路脱敏样本（2026）"
REQUIRED_COLS = ["time", "row", "col", "current_ka", "in_grid"]
MAX_ABS_TOL = 1e-5


def configure_threads(threads: int) -> dict[str, Any]:
    if threads <= 0:
        raise ValueError(f"threads 必须为正整数，收到: {threads}")
    os.environ["POLARS_MAX_THREADS"] = str(threads)
    os.environ["OMP_NUM_THREADS"] = str(threads)
    pa.set_cpu_count(threads)
    if hasattr(pa, "set_io_thread_count"):
        pa.set_io_thread_count(threads)
    return {
        "POLARS_MAX_THREADS": os.environ.get("POLARS_MAX_THREADS"),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "pyarrow_cpu_count": int(pa.cpu_count()),
        "polars_thread_pool_size": int(pl.thread_pool_size()),
        "duckdb_threads": int(threads),
    }


def _detect_cpu_model() -> str:
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if isinstance(name, str) and name.strip():
                    return name.strip()
        except OSError:
            pass
    proc = platform.processor().strip()
    return proc or platform.machine() or "unknown"


def collect_environment(threads: int) -> dict[str, Any]:
    thread_settings = configure_threads(threads)
    vm = psutil.virtual_memory()
    return {
        "cpu_model": _detect_cpu_model(),
        "physical_cores": psutil.cpu_count(logical=False) or 1,
        "logical_cores": psutil.cpu_count(logical=True) or os.cpu_count() or 1,
        "total_ram_gib": round(vm.total / (1024**3), 2),
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "python_version": platform.python_version(),
        "threads_pinned": int(threads),
        "thread_settings": thread_settings,
        "versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "pyarrow": pa.__version__,
            "duckdb": duckdb.__version__,
            "polars": pl.__version__,
        },
    }


def _duck_path(path: Path) -> str:
    return path.resolve().as_posix().replace("'", "''")


def _dir_parquet_bytes(events_dir: Path) -> tuple[int, int]:
    files = list(events_dir.glob("date=*/*.parquet"))
    partitions = len([d for d in events_dir.glob("date=*") if d.is_dir()])
    total_bytes = sum(f.stat().st_size for f in files if f.is_file())
    return total_bytes, partitions


def build_csv_gz(raw_csv: Path, out_gz: Path) -> tuple[int, int]:
    raw_bytes = raw_csv.stat().st_size
    out_gz.parent.mkdir(parents=True, exist_ok=True)
    with raw_csv.open("rb") as src, gzip.open(out_gz, "wb", compresslevel=6) as dst:
        shutil.copyfileobj(src, dst, length=1 << 20)
    gz_bytes = out_gz.stat().st_size
    return raw_bytes, gz_bytes


def build_partitioned_parquet_from_csv(raw_csv: Path, out_events_dir: Path) -> int:
    """当正式分区 Parquet 不存在（如合成单测）时，在沙箱内按相同 schema 构建按日分区 Parquet。"""
    out_events_dir.mkdir(parents=True, exist_ok=True)
    lp = pd.read_csv(raw_csv, dtype={"stroke_type": "string"})
    lp.insert(0, "event_id", [f"{raw_csv.name}:{i}" for i in range(1, len(lp) + 1)])
    present_cols = ["event_id", *[c for c in m2.EVENT_COLUMNS if c in lp.columns]]
    for req in REQUIRED_COLS:
        if req not in lp.columns:
            raise ValueError(f"输入 CSV 缺少必需列: {req}")
    dates = pd.to_datetime(lp["time"], format="ISO8601").dt.strftime("%Y-%m-%d")
    n_parts = 0
    for date_str in sorted(dates.unique()):
        sub = lp.loc[dates == date_str, present_cols].copy()
        part_dir = out_events_dir / f"date={date_str}"
        part_dir.mkdir(parents=True, exist_ok=True)
        sub.to_parquet(part_dir / "part-000.parquet", index=False, engine="pyarrow", compression="snappy")
        n_parts += 1
    return n_parts


def build_reference_from_csv(
    raw_csv: Path,
    *,
    origin_str: str,
    total_frames: int,
    rows: int,
    cols: int,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    origin_ts = pd.Timestamp(origin_str)
    df = pd.read_csv(raw_csv, usecols=REQUIRED_COLS)
    total_rows = int(len(df))
    ig = df.loc[df["in_grid"] == 1]
    in_grid_rows = int(len(ig))

    counts = np.zeros((total_frames, rows, cols), dtype=np.int64)
    max_abs = np.zeros((total_frames, rows, cols), dtype=np.float32)
    if in_grid_rows > 0:
        ts = pd.to_datetime(ig["time"], format="ISO8601")
        frames = ((ts - origin_ts) // pd.Timedelta(seconds=900)).to_numpy(dtype=np.int64)
        r_arr = ig["row"].to_numpy(dtype=np.int64)
        c_arr = ig["col"].to_numpy(dtype=np.int64)
        abs_ka = np.abs(ig["current_ka"].to_numpy(dtype=np.float32))
        if frames.min() < 0 or frames.max() >= total_frames:
            raise ValueError(f"基准落雷帧号越界: [{frames.min()}, {frames.max()}] vs [0, {total_frames})")
        if r_arr.min() < 0 or r_arr.max() >= rows or c_arr.min() < 0 or c_arr.max() >= cols:
            raise ValueError("基准落雷格点越界")
        np.add.at(counts, (frames, r_arr, c_arr), 1)
        np.maximum.at(max_abs, (frames, r_arr, c_arr), abs_ka)
    return counts, max_abs, total_rows, in_grid_rows


def _pandas_df_to_grid(
    df: pd.DataFrame,
    *,
    origin_ts: pd.Timestamp,
    total_frames: int,
    rows: int,
    cols: int,
) -> tuple[np.ndarray, np.ndarray]:
    ig = df.loc[df["in_grid"] == 1]
    counts = np.zeros((total_frames, rows, cols), dtype=np.int64)
    max_abs = np.zeros((total_frames, rows, cols), dtype=np.float32)
    if ig.empty:
        return counts, max_abs
    ts = pd.to_datetime(ig["time"], format="ISO8601")
    frame_idx = ((ts - origin_ts) // pd.Timedelta(seconds=900)).to_numpy(dtype=np.int64)
    r_arr = ig["row"].to_numpy(dtype=np.int64)
    c_arr = ig["col"].to_numpy(dtype=np.int64)
    if frame_idx.min() < 0 or frame_idx.max() >= total_frames:
        raise ValueError("pandas 聚合 frame_idx 越界")
    if r_arr.min() < 0 or r_arr.max() >= rows or c_arr.min() < 0 or c_arr.max() >= cols:
        raise ValueError("pandas 聚合格点越界")
    work = pd.DataFrame(
        {
            "frame_idx": frame_idx,
            "row": r_arr,
            "col": c_arr,
            "abs_ka": np.abs(ig["current_ka"].to_numpy(dtype=np.float64)),
        },
        copy=False,
    )
    grouped = work.groupby(["frame_idx", "row", "col"], sort=False, as_index=False).agg(
        cnt=("abs_ka", "size"),
        max_abs=("abs_ka", "max"),
    )
    gf = grouped["frame_idx"].to_numpy(dtype=np.int64)
    gr = grouped["row"].to_numpy(dtype=np.int64)
    gc = grouped["col"].to_numpy(dtype=np.int64)
    counts[gf, gr, gc] = grouped["cnt"].to_numpy(dtype=np.int64)
    max_abs[gf, gr, gc] = grouped["max_abs"].to_numpy(dtype=np.float64).astype(np.float32)
    return counts, max_abs


def engine_pandas_csv_gz(
    csv_gz_path: Path,
    *,
    origin_str: str,
    total_frames: int,
    rows: int,
    cols: int,
) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(csv_gz_path, compression="gzip", usecols=REQUIRED_COLS)
    return _pandas_df_to_grid(
        df,
        origin_ts=pd.Timestamp(origin_str),
        total_frames=total_frames,
        rows=rows,
        cols=cols,
    )


def engine_pandas_parquet(
    events_dir: Path,
    *,
    origin_str: str,
    total_frames: int,
    rows: int,
    cols: int,
) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_parquet(events_dir, engine="pyarrow", columns=REQUIRED_COLS)
    return _pandas_df_to_grid(
        df,
        origin_ts=pd.Timestamp(origin_str),
        total_frames=total_frames,
        rows=rows,
        cols=cols,
    )


def engine_duckdb_parquet(
    events_dir: Path,
    *,
    threads: int,
    origin_str: str,
    total_frames: int,
    rows: int,
    cols: int,
) -> tuple[np.ndarray, np.ndarray]:
    glob_pat = _duck_path(events_dir / "date=*" / "*.parquet")
    safe_origin = origin_str.replace("'", "''")
    sql = f"""
        SELECT
            CAST(FLOOR((epoch_us(CAST(time AS TIMESTAMP)) - epoch_us(TIMESTAMP '{safe_origin}')) / 900000000.0) AS BIGINT) AS frame_idx,
            CAST(row AS BIGINT) AS row,
            CAST(col AS BIGINT) AS col,
            COUNT(*)::BIGINT AS cnt,
            MAX(ABS(CAST(current_ka AS DOUBLE))) AS max_abs
        FROM read_parquet('{glob_pat}', hive_partitioning=true)
        WHERE in_grid = 1
        GROUP BY 1, 2, 3
    """
    con = duckdb.connect(":memory:")
    try:
        con.execute(f"SET threads = {int(threads)}")
        res = con.execute(sql).fetchnumpy()
    finally:
        con.close()

    counts = np.zeros((total_frames, rows, cols), dtype=np.int64)
    max_abs = np.zeros((total_frames, rows, cols), dtype=np.float32)
    f_arr = np.asarray(res["frame_idx"], dtype=np.int64)
    if len(f_arr) > 0:
        r_arr = np.asarray(res["row"], dtype=np.int64)
        c_arr = np.asarray(res["col"], dtype=np.int64)
        if f_arr.min() < 0 or f_arr.max() >= total_frames:
            raise ValueError("DuckDB 聚合 frame_idx 越界")
        if r_arr.min() < 0 or r_arr.max() >= rows or c_arr.min() < 0 or c_arr.max() >= cols:
            raise ValueError("DuckDB 聚合格点越界")
        counts[f_arr, r_arr, c_arr] = np.asarray(res["cnt"], dtype=np.int64)
        max_abs[f_arr, r_arr, c_arr] = np.asarray(res["max_abs"], dtype=np.float64).astype(np.float32)
    return counts, max_abs


def engine_polars_parquet(
    events_dir: Path,
    *,
    origin_str: str,
    total_frames: int,
    rows: int,
    cols: int,
) -> tuple[np.ndarray, np.ndarray]:
    glob_pat = (events_dir / "date=*" / "*.parquet").resolve().as_posix()
    origin_dt = datetime.fromisoformat(origin_str)
    lf = (
        pl.scan_parquet(glob_pat, hive_partitioning=True)
        .select(REQUIRED_COLS)
        .filter(pl.col("in_grid") == 1)
        .with_columns(
            (
                (
                    pl.col("time").str.to_datetime("%Y-%m-%d %H:%M:%S%.f", strict=True)
                    - pl.lit(origin_dt)
                )
                .dt.total_microseconds()
                .floordiv(900_000_000)
            )
            .cast(pl.Int64)
            .alias("frame_idx"),
            pl.col("current_ka").cast(pl.Float64).abs().alias("abs_ka"),
        )
        .group_by(["frame_idx", "row", "col"])
        .agg(
            pl.len().cast(pl.Int64).alias("cnt"),
            pl.col("abs_ka").max().alias("max_abs"),
        )
    )
    agg = lf.collect()

    counts = np.zeros((total_frames, rows, cols), dtype=np.int64)
    max_abs = np.zeros((total_frames, rows, cols), dtype=np.float32)
    if agg.height > 0:
        f_arr = agg["frame_idx"].to_numpy().astype(np.int64, copy=False)
        r_arr = agg["row"].to_numpy().astype(np.int64, copy=False)
        c_arr = agg["col"].to_numpy().astype(np.int64, copy=False)
        if f_arr.min() < 0 or f_arr.max() >= total_frames:
            raise ValueError("Polars 聚合 frame_idx 越界")
        if r_arr.min() < 0 or r_arr.max() >= rows or c_arr.min() < 0 or c_arr.max() >= cols:
            raise ValueError("Polars 聚合格点越界")
        counts[f_arr, r_arr, c_arr] = agg["cnt"].to_numpy().astype(np.int64, copy=False)
        max_abs[f_arr, r_arr, c_arr] = agg["max_abs"].to_numpy().astype(np.float64, copy=False).astype(np.float32)
    return counts, max_abs


def _verify_grid_reconciliation(
    name: str,
    counts: np.ndarray,
    max_abs: np.ndarray,
    ref_counts: np.ndarray,
    ref_max_abs: np.ndarray,
    *,
    scale: int = 1,
    expected_in_grid_sum: int,
    tol: float = MAX_ABS_TOL,
) -> dict[str, Any]:
    actual_sum = int(counts.sum())
    target_counts = ref_counts * int(scale)
    counts_exact = bool(np.array_equal(counts, target_counts))
    max_diff = float(np.max(np.abs(max_abs - ref_max_abs))) if max_abs.size else 0.0
    max_ok = bool(max_diff <= tol)
    sum_ok = bool(actual_sum == expected_in_grid_sum)
    if not (sum_ok and counts_exact and max_ok):
        mismatch_cells = int(np.sum(counts != target_counts))
        raise RuntimeError(
            f"[{name}] 逐帧逐格对账门禁失败 (scale={scale}x): "
            f"sum={actual_sum} (expected {expected_in_grid_sum}), "
            f"counts_exact={counts_exact} (mismatch_cells={mismatch_cells}), "
            f"max_abs_diff={max_diff:.6g} (tol={tol})"
        )
    return {
        "in_grid_sum": actual_sum,
        "expected_in_grid_sum": expected_in_grid_sum,
        "counts_exact_match": counts_exact,
        "max_abs_ka_max_diff": round(max_diff, 8),
        "max_abs_ka_tol": tol,
        "passed": True,
    }


def _benchmark_callable(
    fn,
    *,
    warmup: int,
    repeats: int,
) -> tuple[list[float], list[float], float, np.ndarray, np.ndarray]:
    if repeats <= 0:
        raise ValueError("repeats 必须 >= 1")
    warmup_ms: list[float] = []
    last_counts: np.ndarray | None = None
    last_max: np.ndarray | None = None
    for _ in range(max(0, warmup)):
        t0 = time.perf_counter()
        last_counts, last_max = fn()
        warmup_ms.append(round((time.perf_counter() - t0) * 1000.0, 3))
    runs_ms: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        counts, max_abs = fn()
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        runs_ms.append(elapsed_ms)
        if last_counts is not None and not np.array_equal(counts, last_counts):
            raise RuntimeError("同一引擎多次重复运行 counts 结果不一致")
        last_counts, last_max = counts, max_abs
    assert last_counts is not None and last_max is not None
    median_ms = round(float(statistics.median(runs_ms)), 3)
    return warmup_ms, runs_ms, median_ms, last_counts, last_max


def _build_scaled_sandbox_dataset(
    source_events_dir: Path,
    scale_dir: Path,
    *,
    scale: int,
    threads: int,
    expected_total_rows: int,
    expected_in_grid_rows: int,
    expected_partitions: int,
) -> dict[str, Any]:
    if scale < 1:
        raise ValueError(f"放大倍数必须 >= 1，收到: {scale}")
    scale_events_dir = scale_dir / "events"
    scale_events_dir.mkdir(parents=True, exist_ok=True)

    part_dirs = sorted([d for d in source_events_dir.glob("date=*") if d.is_dir()])
    if not part_dirs:
        raise FileNotFoundError(f"未找到任何日期分区目录: {source_events_dir}")

    t_write = time.perf_counter()
    for part_dir in part_dirs:
        part_files = sorted(part_dir.glob("*.parquet"))
        tables = [pq.ParquetFile(pf).read() for pf in part_files]
        day_table = tables[0] if len(tables) == 1 else pa.concat_tables(tables)
        scaled_table = day_table if scale == 1 else pa.concat_tables([day_table] * scale)
        out_part_dir = scale_events_dir / part_dir.name
        out_part_dir.mkdir(parents=True, exist_ok=True)
        pq.write_table(scaled_table, out_part_dir / "part-000.parquet", compression="snappy")
    parquet_write_ms = round((time.perf_counter() - t_write) * 1000.0, 3)

    t_db = time.perf_counter()
    db_path = scale_dir / f"warehouse_{scale}x.duckdb"
    con = duckdb.connect(str(db_path))
    try:
        con.execute(f"SET threads = {int(threads)}")
        glob_pat = _duck_path(scale_events_dir / "date=*" / "*.parquet")
        con.execute(
            f"CREATE OR REPLACE VIEW events AS SELECT * FROM read_parquet('{glob_pat}', hive_partitioning=true)"
        )
        total_rows, in_grid_rows, n_dates = con.execute(
            """
            SELECT
                COUNT(*)::BIGINT,
                COALESCE(SUM(CASE WHEN in_grid = 1 THEN 1 ELSE 0 END), 0)::BIGINT,
                COUNT(DISTINCT date)::BIGINT
            FROM events
            """
        ).fetchone()
    finally:
        con.close()
    duckdb_view_ms = round((time.perf_counter() - t_db) * 1000.0, 3)
    table_build_ms = round(parquet_write_ms + duckdb_view_ms, 3)

    parquet_bytes, partitions = _dir_parquet_bytes(scale_events_dir)
    target_total = expected_total_rows * scale
    target_in_grid = expected_in_grid_rows * scale
    if int(total_rows) != target_total or int(in_grid_rows) != target_in_grid or int(n_dates) != expected_partitions:
        raise RuntimeError(
            f"[{scale}x 建表对账失败] total_rows={total_rows} (expected {target_total}), "
            f"in_grid={in_grid_rows} (expected {target_in_grid}), "
            f"dates={n_dates} (expected {expected_partitions})"
        )

    return {
        "events_dir": scale_events_dir,
        "total_rows": int(total_rows),
        "expected_total_rows": target_total,
        "in_grid_rows": int(in_grid_rows),
        "expected_in_grid_rows": target_in_grid,
        "partitions": partitions,
        "parquet_bytes": parquet_bytes,
        "parquet_mib": round(parquet_bytes / (1024 * 1024), 2),
        "parquet_write_ms": parquet_write_ms,
        "duckdb_view_ms": duckdb_view_ms,
        "table_build_ms": table_build_ms,
    }


def run_benchmark(
    *,
    threads: int = 4,
    repeats: int = 3,
    warmup: int = 1,
    scales: Sequence[int] = (10, 50),
    raw_csv: Path | None = None,
    events_dir: Path | None = None,
    runtime_dir: Path | None = None,
    output_path: Path | None = None,
    refresh_reports: bool = False,
    report_version: str = "202606-v2",
    origin_str: str = "2026-06-01 00:00:00",
    total_frames: int = C.TOTAL_FRAMES,
    rows: int = C.ROWS,
    cols: int = C.COLS,
    expected_total_rows: int | None = None,
    expected_in_grid_rows: int | None = None,
) -> dict[str, Any]:
    env_info = collect_environment(threads)
    default_raw = (C.RAW_DIR / C.LIGHTNING_FILE).resolve()
    raw_csv_path = (raw_csv or default_raw).resolve()
    if not raw_csv_path.is_file():
        raise FileNotFoundError(f"缺少原始落雷 CSV 文件: {raw_csv_path}")

    is_official_raw = raw_csv_path == default_raw
    if expected_total_rows is None and is_official_raw:
        expected_total_rows = C.EXPECTED_TOTAL_STROKES
    if expected_in_grid_rows is None and is_official_raw:
        expected_in_grid_rows = C.EXPECTED_IN_GRID_STROKES

    runtime_root = (runtime_dir or (C.RESULTS_DIR / "runtime")).resolve()
    runtime_root.mkdir(parents=True, exist_ok=True)
    sandbox_dir = runtime_root / f"m2_bench_{uuid.uuid4().hex}"
    sandbox_dir.mkdir(parents=True, exist_ok=False)

    # 安全红线断言：临时沙箱绝不位于 artifacts 或 warehouse 目录内
    artifacts_resolved = C.ARTIFACTS_DIR.resolve()
    warehouse_resolved = C.WAREHOUSE_DIR.resolve()
    if artifacts_resolved in sandbox_dir.parents or warehouse_resolved in sandbox_dir.parents:
        shutil.rmtree(sandbox_dir, ignore_errors=True)
        raise RuntimeError(f"严禁在 artifacts 或 warehouse 下创建压测沙箱: {sandbox_dir}")

    try:
        ref_counts, ref_max_abs, csv_total_rows, csv_in_grid_rows = build_reference_from_csv(
            raw_csv_path,
            origin_str=origin_str,
            total_frames=total_frames,
            rows=rows,
            cols=cols,
        )
        target_total_1x = expected_total_rows if expected_total_rows is not None else csv_total_rows
        target_in_grid_1x = expected_in_grid_rows if expected_in_grid_rows is not None else csv_in_grid_rows
        if csv_total_rows != target_total_1x or csv_in_grid_rows != target_in_grid_1x:
            raise RuntimeError(
                f"1x CSV 行数对账失败: total={csv_total_rows} (expected {target_total_1x}), "
                f"in_grid={csv_in_grid_rows} (expected {target_in_grid_1x})"
            )

        # 若在正式数据集且存在 B 侧标准 lightning_grid_15min.npz，额外与标准格点场核对
        baseline_npz_verified = False
        npz_path = C.PROCESSED_DIR / "lightning_grid_15min.npz"
        if is_official_raw and npz_path.is_file() and (total_frames, rows, cols) == (C.TOTAL_FRAMES, C.ROWS, C.COLS):
            with np.load(npz_path, allow_pickle=False) as npz:
                npz_counts = np.asarray(npz["counts"], dtype=np.int64)
                npz_max = np.asarray(npz["max_abs_ka"], dtype=np.float32)
            _verify_grid_reconciliation(
                "official_npz_baseline",
                ref_counts,
                ref_max_abs,
                npz_counts,
                npz_max,
                scale=1,
                expected_in_grid_sum=target_in_grid_1x,
            )
            baseline_npz_verified = True

        # 1) 在沙箱内构建 CSV.gz
        csv_gz_path = sandbox_dir / "lightning_points_202606.csv.gz"
        raw_csv_bytes, csv_gz_bytes = build_csv_gz(raw_csv_path, csv_gz_path)

        # 2) 确定 1x 分区 Parquet 来源（优先使用正式发布包只读 events，不存在则在沙箱内按同 schema 构建）
        candidate_events = (
            events_dir.resolve()
            if events_dir is not None
            else (C.ARTIFACTS_DIR / report_version / "events").resolve()
        )
        if candidate_events.is_dir() and any(candidate_events.glob("date=*/*.parquet")):
            active_events_1x = candidate_events
            try:
                parquet_source_label = candidate_events.relative_to(C.REPO_ROOT).as_posix()
            except ValueError:
                parquet_source_label = candidate_events.as_posix()
        else:
            active_events_1x = sandbox_dir / "events_1x"
            build_partitioned_parquet_from_csv(raw_csv_path, active_events_1x)
            parquet_source_label = "sandbox_generated_same_schema"

        parquet_1x_bytes, parquet_1x_partitions = _dir_parquet_bytes(active_events_1x)

        # 3) 四引擎 1x 计时与逐帧逐格对账
        engine_specs = [
            (
                "pandas_csv_gz",
                "pandas CSV.gz",
                "CSV.gz（单文件流式解压 + 5 列裁剪）",
                csv_gz_bytes,
                lambda: engine_pandas_csv_gz(
                    csv_gz_path,
                    origin_str=origin_str,
                    total_frames=total_frames,
                    rows=rows,
                    cols=cols,
                ),
            ),
            (
                "pandas_parquet",
                "pandas Parquet",
                f"Parquet（{parquet_1x_partitions} 日期分区 + PyArrow 5 列裁剪）",
                parquet_1x_bytes,
                lambda: engine_pandas_parquet(
                    active_events_1x,
                    origin_str=origin_str,
                    total_frames=total_frames,
                    rows=rows,
                    cols=cols,
                ),
            ),
            (
                "duckdb_parquet",
                "DuckDB Parquet",
                f"Parquet（{parquet_1x_partitions} Hive 分区 + 列裁剪 + WHERE 下推 SQL）",
                parquet_1x_bytes,
                lambda: engine_duckdb_parquet(
                    active_events_1x,
                    threads=threads,
                    origin_str=origin_str,
                    total_frames=total_frames,
                    rows=rows,
                    cols=cols,
                ),
            ),
            (
                "polars_parquet",
                "Polars Parquet",
                f"Parquet（{parquet_1x_partitions} Hive 分区 + Lazy scan 列裁剪 + 谓词下推）",
                parquet_1x_bytes,
                lambda: engine_polars_parquet(
                    active_events_1x,
                    origin_str=origin_str,
                    total_frames=total_frames,
                    rows=rows,
                    cols=cols,
                ),
            ),
        ]

        engines_1x_results: list[dict[str, Any]] = []
        engine_outputs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for eng_id, eng_label, fmt_desc, in_bytes, runner in engine_specs:
            w_ms, r_ms, med_ms, counts_arr, max_arr = _benchmark_callable(
                runner,
                warmup=warmup,
                repeats=repeats,
            )
            recon = _verify_grid_reconciliation(
                eng_id,
                counts_arr,
                max_arr,
                ref_counts,
                ref_max_abs,
                scale=1,
                expected_in_grid_sum=target_in_grid_1x,
            )
            engine_outputs[eng_id] = (counts_arr, max_arr)
            engines_1x_results.append(
                {
                    "engine": eng_id,
                    "label": eng_label,
                    "input_format": fmt_desc,
                    "input_bytes": int(in_bytes),
                    "input_mib": round(in_bytes / (1024 * 1024), 2),
                    "threads": int(threads),
                    "warmup_ms": w_ms,
                    "runs_ms": r_ms,
                    "median_ms": med_ms,
                    "reconciliation": recon,
                }
            )

        base_csv_median = max(engines_1x_results[0]["median_ms"], 1e-6)
        for item in engines_1x_results:
            item["speedup_vs_pandas_csv_gz"] = round(base_csv_median / max(item["median_ms"], 1e-6), 2)

        # 四引擎两两逐格交叉核验
        eng_names = list(engine_outputs.keys())
        first_counts, first_max = engine_outputs[eng_names[0]]
        pairwise_max_diff = 0.0
        for other_name in eng_names[1:]:
            oc, om = engine_outputs[other_name]
            if not np.array_equal(first_counts, oc):
                raise RuntimeError(f"四引擎交叉对账失败: {eng_names[0]} 与 {other_name} counts 不一致")
            diff = float(np.max(np.abs(first_max - om))) if first_max.size else 0.0
            pairwise_max_diff = max(pairwise_max_diff, diff)
            if diff > MAX_ABS_TOL:
                raise RuntimeError(f"四引擎交叉对账失败: {eng_names[0]} 与 {other_name} max_abs 差值 {diff} > {MAX_ABS_TOL}")

        duck_1x_median = next(x["median_ms"] for x in engines_1x_results if x["engine"] == "duckdb_parquet")
        polars_1x_median = next(x["median_ms"] for x in engines_1x_results if x["engine"] == "polars_parquet")

        # 4) 10× / 50× 隔离沙箱放大建表与重聚合压测（每个倍数执行完毕立即删除子沙箱以控制磁盘峰值）
        scaled_results: list[dict[str, Any]] = []
        for scale in scales:
            scale_int = int(scale)
            scale_dir = sandbox_dir / f"scale_{scale_int}x"
            scale_cleaned = False
            try:
                build_info = _build_scaled_sandbox_dataset(
                    active_events_1x,
                    scale_dir,
                    scale=scale_int,
                    threads=threads,
                    expected_total_rows=target_total_1x,
                    expected_in_grid_rows=target_in_grid_1x,
                    expected_partitions=parquet_1x_partitions,
                )
                scale_events_dir: Path = build_info["events_dir"]
                target_scaled_in_grid = target_in_grid_1x * scale_int

                dw_ms, dr_ms, d_med_ms, d_counts, d_max = _benchmark_callable(
                    lambda: engine_duckdb_parquet(
                        scale_events_dir,
                        threads=threads,
                        origin_str=origin_str,
                        total_frames=total_frames,
                        rows=rows,
                        cols=cols,
                    ),
                    warmup=warmup,
                    repeats=repeats,
                )
                d_recon = _verify_grid_reconciliation(
                    f"duckdb_parquet_{scale_int}x",
                    d_counts,
                    d_max,
                    ref_counts,
                    ref_max_abs,
                    scale=scale_int,
                    expected_in_grid_sum=target_scaled_in_grid,
                )

                pw_ms, pr_ms, p_med_ms, p_counts, p_max = _benchmark_callable(
                    lambda: engine_polars_parquet(
                        scale_events_dir,
                        origin_str=origin_str,
                        total_frames=total_frames,
                        rows=rows,
                        cols=cols,
                    ),
                    warmup=warmup,
                    repeats=repeats,
                )
                p_recon = _verify_grid_reconciliation(
                    f"polars_parquet_{scale_int}x",
                    p_counts,
                    p_max,
                    ref_counts,
                    ref_max_abs,
                    scale=scale_int,
                    expected_in_grid_sum=target_scaled_in_grid,
                )
                if not np.array_equal(d_counts, p_counts):
                    raise RuntimeError(f"{scale_int}x DuckDB 与 Polars 逐格 counts 不一致")
            finally:
                if scale_dir.exists():
                    shutil.rmtree(scale_dir)
                scale_cleaned = not scale_dir.exists()

            scaled_results.append(
                {
                    "scale": scale_int,
                    "total_rows": build_info["total_rows"],
                    "expected_total_rows": build_info["expected_total_rows"],
                    "in_grid_rows": build_info["in_grid_rows"],
                    "expected_in_grid_rows": build_info["expected_in_grid_rows"],
                    "partitions": build_info["partitions"],
                    "parquet_bytes": build_info["parquet_bytes"],
                    "parquet_mib": build_info["parquet_mib"],
                    "parquet_write_ms": build_info["parquet_write_ms"],
                    "duckdb_view_ms": build_info["duckdb_view_ms"],
                    "table_build_ms": build_info["table_build_ms"],
                    "threads": int(threads),
                    "duckdb_parquet": {
                        "warmup_ms": dw_ms,
                        "runs_ms": dr_ms,
                        "median_ms": d_med_ms,
                        "scaling_vs_1x": round(d_med_ms / max(duck_1x_median, 1e-6), 2),
                        "reconciliation": d_recon,
                    },
                    "polars_parquet": {
                        "warmup_ms": pw_ms,
                        "runs_ms": pr_ms,
                        "median_ms": p_med_ms,
                        "scaling_vs_1x": round(p_med_ms / max(polars_1x_median, 1e-6), 2),
                        "reconciliation": p_recon,
                    },
                    "reconciliation_passed": True,
                    "sandbox_cleaned": scale_cleaned,
                }
            )
    finally:
        if sandbox_dir.exists():
            shutil.rmtree(sandbox_dir)

    if sandbox_dir.exists():
        raise RuntimeError(f"临时沙箱目录清理失败: {sandbox_dir}")

    try:
        sandbox_root_label = runtime_root.relative_to(C.REPO_ROOT).as_posix()
    except ValueError:
        sandbox_root_label = runtime_root.as_posix()

    payload: dict[str, Any] = {
        "schema": "c-m2-perf-v1",
        "generated_at": now_iso(),
        "dataset": DATASET_LABEL,
        "version": report_version,
        "grid_shape": [int(total_frames), int(rows), int(cols)],
        "frame_minutes": C.FRAME_MINUTES,
        "origin": origin_str,
        "threads": int(threads),
        "warmup_runs": int(warmup),
        "repeats": int(repeats),
        "environment": env_info,
        "inputs_1x": {
            "total_rows": csv_total_rows,
            "in_grid_rows": csv_in_grid_rows,
            "out_grid_rows": csv_total_rows - csv_in_grid_rows,
            "raw_csv_bytes": raw_csv_bytes,
            "raw_csv_mib": round(raw_csv_bytes / (1024 * 1024), 2),
            "csv_gz_bytes": csv_gz_bytes,
            "csv_gz_mib": round(csv_gz_bytes / (1024 * 1024), 2),
            "parquet_1x_bytes": parquet_1x_bytes,
            "parquet_1x_mib": round(parquet_1x_bytes / (1024 * 1024), 2),
            "parquet_partitions": parquet_1x_partitions,
            "parquet_source": parquet_source_label,
        },
        "engines_1x": engines_1x_results,
        "reconciliation_1x": {
            "all_engines_passed": True,
            "pairwise_counts_identical": True,
            "pairwise_max_abs_diff": round(pairwise_max_diff, 8),
            "official_npz_verified": baseline_npz_verified,
            "expected_in_grid_strokes": target_in_grid_1x,
        },
        "scaled_stress": scaled_results,
        "sandbox": {
            "sandbox_root": sandbox_root_label,
            "cleaned": not sandbox_dir.exists(),
            "note": "放大压测数据仅在 results/runtime/m2_bench_<uuid>/ 隔离沙箱内生成与核验，执行完毕立即清理，严禁写入 artifacts/ 或 data/warehouse/，不参与建模。",
        },
        "all_ok": True,
    }

    final_output = (output_path or (C.RESULTS_DIR / "handoff_c_perf.json")).resolve()
    write_json(final_output, payload)

    if refresh_reports:
        m2.write_m2_reports(version=report_version, results_dir=final_output.parent)

    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="C 侧 M2 四引擎对比与 10×/50× 隔离沙箱放大压测")
    parser.add_argument("--threads", type=int, default=4, help="固定引擎计算线程数（默认 4）")
    parser.add_argument("--repeats", type=int, default=3, help="正式计时重复次数，取中位数（默认 3）")
    parser.add_argument("--warmup", type=int, default=1, help="正式计时前预热次数（默认 1）")
    parser.add_argument("--scales", type=int, nargs="*", default=[10, 50], help="沙箱放大倍数列表（默认 10 50）")
    parser.add_argument("--refresh-reports", action="store_true", help="压测完成后调用 pipeline.m2.write_m2_reports 刷新汇总报告")
    parser.add_argument(
        "--output",
        type=Path,
        default=C.RESULTS_DIR / "handoff_c_perf.json",
        help="压测结果 JSON 输出路径（默认 results/handoff_c_perf.json）",
    )
    parser.add_argument("--report-version", default="202606-v2", help="刷新 M2 报告所使用的版本号（默认 202606-v2）")
    parser.add_argument("--raw-csv", type=Path, default=None, help="可选自定义落雷 CSV 输入路径（供测试使用）")
    parser.add_argument("--events-dir", type=Path, default=None, help="可选自定义 1× 分区 Parquet 目录（供测试使用）")
    parser.add_argument("--runtime-dir", type=Path, default=None, help="可选沙箱父目录（默认 results/runtime）")
    parser.add_argument("--origin", default="2026-06-01 00:00:00", help="起始时刻（默认 2026-06-01 00:00:00）")
    parser.add_argument("--total-frames", type=int, default=C.TOTAL_FRAMES, help="15 min 总帧数（默认 2880）")
    parser.add_argument("--rows", type=int, default=C.ROWS, help="网格行数（默认 65）")
    parser.add_argument("--cols", type=int, default=C.COLS, help="网格列数（默认 71）")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    payload = run_benchmark(
        threads=args.threads,
        repeats=args.repeats,
        warmup=args.warmup,
        scales=args.scales,
        raw_csv=args.raw_csv,
        events_dir=args.events_dir,
        runtime_dir=args.runtime_dir,
        output_path=args.output,
        refresh_reports=args.refresh_reports,
        report_version=args.report_version,
        origin_str=args.origin,
        total_frames=args.total_frames,
        rows=args.rows,
        cols=args.cols,
    )
    print(f"[M2-Benchmark] version={payload['version']} threads={payload['threads']} repeats={payload['repeats']}")
    for eng in payload["engines_1x"]:
        print(
            f"  1x {eng['engine']:16s}: median={eng['median_ms']:8.3f} ms "
            f"runs={eng['runs_ms']} speedup={eng['speedup_vs_pandas_csv_gz']:.2f}x "
            f"in_grid={eng['reconciliation']['in_grid_sum']}"
        )
    for sc in payload["scaled_stress"]:
        print(
            f"  {sc['scale']:2d}x rows={sc['total_rows']:,} in_grid={sc['in_grid_rows']:,} "
            f"size={sc['parquet_mib']:.2f} MiB build={sc['table_build_ms']:.3f} ms "
            f"duckdb={sc['duckdb_parquet']['median_ms']:.3f} ms "
            f"polars={sc['polars_parquet']['median_ms']:.3f} ms "
            f"cleaned={sc['sandbox_cleaned']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
