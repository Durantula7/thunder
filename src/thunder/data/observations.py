"""Load raw CSV once, or query immutable Parquet partitions. Stable order on numeric IDs."""

from __future__ import annotations

import math
import re
import shutil
from collections import Counter, OrderedDict, defaultdict
from contextlib import closing
from datetime import date, datetime
from pathlib import Path
from threading import Lock
from uuid import uuid4

import duckdb

from thunder.config import RAW_CSV_FILES
from thunder.data import require, signature
from thunder.exceptions import DataNotReadyError, ResourceNotFoundError, ThunderError

EVENT_FILE = RAW_CSV_FILES[0]
WEATHER = ("precip", "temp", "rh", "press", "ws")
TABLES = tuple(Path(name).stem for name in RAW_CSV_FILES[1:])


def _records(cursor):
    names = [col[0] for col in cursor.description]
    return [dict(zip(names, row)) for row in cursor.fetchall()]


def _unique(records, key, size=None):
    result = {r[key]: r for r in records if r[key] is not None}
    require(
        len(result) == len(records) and (size is None or size == len(records)),
        f"{key} 主键重复、缺失或行数不符。",
    )
    return result


def _required_columns(db, table: str, expected: set[str]) -> None:
    names = {row[0] for row in db.execute(f"DESCRIBE {table}").fetchall()}
    require(expected <= names, f"{table} 缺少课程发布格式要求的列。")


class Atlas:
    def __init__(self, db, fixture):
        cells = _records(db.execute('SELECT cell_id,"row",col,cx_m,cy_m FROM grid_2km'))
        self.centers = {
            k: complex(float(v["cx_m"]), float(v["cy_m"])) for k, v in _unique(cells, "cell_id", 4615).items()
        }
        require(
            all(
                0 <= r["row"] < 65
                and 0 <= r["col"] < 71
                and r["cell_id"] == 71 * r["row"] + r["col"]
                and math.isfinite(abs(self.centers[r["cell_id"]]))
                for r in cells
            ),
            "网格坐标非法。",
        )
        self.east = (self.centers[70] - self.centers[0]) / 70
        self.north = (self.centers[4544] - self.centers[0]) / 64
        require(self.east and self.north, "无法核实网格投影。")
        lines = _records(
            db.execute("""SELECT line_id, tower_count, voltage_kv::DOUBLE voltage_kv,
            historical_fault_count, network_length_km::DOUBLE network_length_km, status FROM lines ORDER BY line_id""")
        )
        self.lines = _unique(lines, "line_id", 10)
        require(set(self.lines) == {f"FDR-{i:02d}" for i in range(1, 11)}, "线路编号不符。")
        for line in lines:
            require(
                line["status"] == "在运"
                and line["voltage_kv"] == 10
                and math.isfinite(line["network_length_km"])
                and line["network_length_km"] > 0
                and type(line["historical_fault_count"]) is int
                and line["historical_fault_count"] >= 0,
                "线路台账属性无效。",
            )
            line["towers"] = []
        towers = _records(
            db.execute("""SELECT tower_id, line_id, cell_id, grid_row, grid_col, in_grid, x_m, y_m,
                    path_m::DOUBLE path_m FROM towers ORDER BY path_m,tower_id""")
        )
        _unique(towers, "tower_id", None if fixture else 2272)
        for t in towers:
            cid = t["cell_id"]
            require(
                t["line_id"] in self.lines
                and t["in_grid"] == 1
                and divmod(cid, 71) == (t["grid_row"], t["grid_col"])
                and math.isfinite(t["path_m"]),
                "杆塔未正确关联线路或格点。",
            )
            x, y = self.xy(cid, t["x_m"], t["y_m"])
            self.lines[t["line_id"]]["towers"].append(
                {"tower_id": t["tower_id"], "cell_id": cid, "x": x, "y": y, "path_m": t["path_m"]}
            )
        self.weights = {}
        self.line_ids = defaultdict(list)
        for k, line in self.lines.items():
            require(len(line["towers"]) == line["tower_count"] > 0, "台账杆塔数量不符。")
            self.weights[k] = Counter(t["cell_id"] for t in line["towers"])
            for cell in self.weights[k]:
                self.line_ids[cell].append(k)
        self.faults = defaultdict(list)
        rows = _records(
            db.execute("""SELECT fault_id,line_id,fault_time::TIMESTAMP AS fault_time,
            fault_type,measure_category,outage_duration_min::DOUBLE outage_duration_min,
            affected_users::DOUBLE affected_users FROM faults ORDER BY fault_time DESC, fault_id""")
        )
        _unique(rows, "fault_id", None if fixture else 23)
        for r in rows:
            line_id = r.pop("line_id")
            require(line_id in self.lines and r["fault_time"] and r["fault_type"], "故障表关联或时刻不符。")
            r["fault_time"] = r["fault_time"].isoformat()
            if r["affected_users"] is not None:
                require(r["affected_users"].is_integer() and r["affected_users"] >= 0, "影响用户数非法。")
                r["affected_users"] = int(r["affected_users"])
            require(
                r["outage_duration_min"] is None or math.isfinite(r["outage_duration_min"]), "停电时长非法。"
            )
            self.faults[line_id].append(r)
        self.measures = _unique(
            _records(
                db.execute("""SELECT measure_id,category,measure_text,
            applicable_voltage,source_type,citation,priority FROM measures_library""")
            ),
            "measure_id",
            18,
        )
        self.regulations = _unique(
            _records(
                db.execute("""SELECT reg_id,title,code,issuer,year,
            relevant_content,citation FROM regulations_index""")
            ),
            "reg_id",
            8,
        )
        for records, prefix in ((self.measures, "M"), (self.regulations, "R")):
            require(
                set(records) == {f"{prefix}{i:03d}" for i in range(1, len(records) + 1)}
                and all(
                    v not in (None, "") for row in records.values() for k, v in row.items() if k != "year"
                ),
                "知识库编号或引用缺失。",
            )

    def xy(self, cell_id, x_m, y_m):
        shift = complex(float(x_m), float(y_m)) - self.centers[cell_id]
        require(math.isfinite(abs(shift)), "投影坐标非法。")
        x = cell_id % 71 + max(-0.5, min(0.5, (shift / self.east).real))
        y = cell_id // 71 + max(-0.5, min(0.5, (shift / self.north).real))
        return round(x, 5), round(y, 5)

    def line(self, line_id):
        if line_id not in self.lines:
            raise ResourceNotFoundError("线路不存在，可选 FDR-01 至 FDR-10。")
        return self.lines[line_id]

    def scope(self, line_id, cell_id):
        if cell_id is not None and (type(cell_id) is not int or not 0 <= cell_id < 4615):
            raise ThunderError("格号须为整数 0 至 4614。", code="INVALID_INPUT", status_code=422)
        if line_id is not None:
            self.line(line_id)
            cells = set(self.weights[line_id])
            return cells if cell_id is None else cells.intersection({cell_id})
        return None if cell_id is None else {cell_id}


class ObservationStore:
    def __init__(self, root: Path, runtime: Path, *, csv: bool, fixture: bool):
        self._temp_dir = runtime / "duckdb" / uuid4().hex
        self._days = OrderedDict()
        self._lock = Lock()
        self._partitions = {}
        self.db = duckdb.connect(
            ":memory:",
            config={
                "threads": "2",
                "memory_limit": "768MB",
                "temp_directory": str(self._temp_dir),
            },
        )
        try:
            self._load(root, csv, fixture)
            self.atlas = Atlas(self.db, fixture)
        except Exception:
            self.close()
            raise

    def _load(self, root, csv, fixture):
        db = self.db
        if not csv:
            require(
                {p.stem for p in (root / "tables").glob("*.parquet")} == set(TABLES),
                "必须发布七张台账和气象表。",
            )
        for name in TABLES:
            if csv:
                db.execute(
                    f"CREATE TABLE {name} AS FROM read_csv(?, sample_size=-1)", [str(root / f"{name}.csv")]
                )
            else:
                db.execute(
                    f"CREATE TABLE {name} AS FROM read_parquet(?)", [str(root / "tables" / f"{name}.parquet")]
                )
        if not fixture:
            # The remaining required columns are validated by named projections below.
            _required_columns(db, "grid_2km", {"x_min", "x_max", "y_min", "y_max", "lon", "lat"})
            _required_columns(
                db,
                "lines",
                {"line_name", "unit", "district", "center_x_m", "center_y_m", "center_lon", "center_lat"},
            )
            _required_columns(
                db, "towers", {"tower_name", "line_name", "sequence", "lon", "lat", "voltage_kv", "status"}
            )
            _required_columns(db, "faults", {"voltage_kv", "cause_l1", "cause_l2", "fault_segment", "source"})
        weather_rows, distinct_rows, invalid = db.execute("""
            SELECT COUNT(*), COUNT(DISTINCT (cell_id,"time")), COUNT(*) FILTER (WHERE
                "time" IS NULL OR cell_id IS NULL OR "row" IS NULL OR col IS NULL OR
                "time"::TIMESTAMP NOT BETWEEN '2026-06-01' AND '2026-06-30 23:00:00' OR
                "time"::TIMESTAMP != date_trunc('hour',"time"::TIMESTAMP) OR "row" NOT BETWEEN 0 AND 64 OR
                col NOT BETWEEN 0 AND 70 OR cell_id != "row"*71+col OR
                NOT isfinite(precip::DOUBLE) OR NOT isfinite(temp::DOUBLE) OR NOT isfinite(press::DOUBLE)
                OR NOT isfinite(ws::DOUBLE) OR NOT isfinite(rh::DOUBLE))
            FROM weather_1h_2km""").fetchall()[0]
        require(
            weather_rows == distinct_rows and not invalid and (fixture or weather_rows == 1416960),
            "气象时刻、格号或行数不符。",
        )
        if csv:
            db.execute(
                """CREATE TABLE events AS SELECT ordinality AS id, "time"::TIMESTAMP AS ts,
                "time"::DATE AS day, current_ka, stroke_type, "row", col, cell_id, in_grid, x_m, y_m
                FROM read_csv(?, parallel=false, sample_size=-1) WITH ORDINALITY ORDER BY day,ts,id""",
                [str(root / EVENT_FILE)],
            )
        else:
            paths = sorted((root / "events").glob("date=*/part-*.parquet"))
            for path in paths:
                day = date.fromisoformat(path.parent.name.split("=")[1])
                self._partitions.setdefault(day, {})[path] = signature(path)
            require(len(self._partitions) == 30, "应有 30 个实况日期分区。")
            db.read_parquet([str(p) for p in paths], hive_partitioning=True).create_view("source_events")
            db.execute("""CREATE VIEW events AS SELECT
                regexp_extract(event_id,'^lightning_points_202606[.]csv:([1-9][0-9]*)$',1)::BIGINT AS id,
                "time"::TIMESTAMP ts, date::DATE AS day, current_ka, stroke_type, "row", col,
                cell_id, in_grid, x_m, y_m, lon, lat FROM source_events""")
        n, ig, unique, start, end, days, fractional, bad = db.execute("""
            SELECT COUNT(*), SUM(in_grid::BIGINT), COUNT(DISTINCT id), MIN(id), MAX(id), COUNT(DISTINCT day),
              COUNT(*) FILTER (WHERE ts != date_trunc('second',ts)),
              COUNT(*) FILTER (WHERE day IS NULL OR ts IS NULL OR day != ts::DATE OR
                day NOT BETWEEN '2026-06-01' AND '2026-06-30' OR ts != date_trunc('millisecond',ts)
                OR in_grid IS NULL OR in_grid NOT IN (0,1) OR current_ka IS NULL OR NOT isfinite(current_ka)
                OR (in_grid=1 AND ("row" IS NULL OR col IS NULL OR cell_id IS NULL OR
                   "row" NOT BETWEEN 0 AND 64 OR col NOT BETWEEN 0 AND 70 OR cell_id != "row"*71+col
                   OR x_m IS NULL OR y_m IS NULL OR NOT isfinite(x_m) OR NOT isfinite(y_m))))
            FROM events""").fetchall()[0]
        require(
            n == unique
            and start == 1
            and end == n
            and days == 30
            and fractional
            and not bad
            and (fixture or (n == 378741 and ig == 372914)),
            "落雷分区、时间、行号、格号或总数校验失败。",
        )

    def covered(self, day):
        try:
            return all(signature(p) == stamp for p, stamp in self._partitions.get(day, {}).items())
        except OSError:
            return False

    @property
    def missing_partitions(self):
        return [d.isoformat() for d in self._partitions if not self.covered(d)]

    def events(self, day: date):
        if not self.covered(day):
            raise DataNotReadyError(f"{day} 实况分区缺失或已变化。")
        with self._lock:
            if day in self._days:
                self._days.move_to_end(day)
                return self._days[day]
            try:
                with closing(self.db.cursor()) as db:
                    rows = db.execute(
                        """SELECT ts,id,cell_id::INT,current_ka::DOUBLE,x_m,y_m,stroke_type
                        FROM events WHERE day=? AND in_grid=1 ORDER BY ts,id""",
                        [day],
                    ).fetchall()
            except duckdb.Error as exc:
                raise DataNotReadyError(f"{day} 实况分区读取失败。") from exc
            if not self.covered(day):
                raise DataNotReadyError(f"{day} 实况分区读取时发生变化。")
            events = []
            for ts, num, cell_id, ka, xm, ym, kind in rows:
                x, y = self.atlas.xy(cell_id, xm, ym)
                events.append(
                    {
                        "time": ts.isoformat(timespec="milliseconds"),
                        "event_id": f"{EVENT_FILE}:{num}",
                        "current_ka": ka,
                        "cell_id": cell_id,
                        "x": x,
                        "y": y,
                        "stroke_type": kind or "",
                        "polarity": "positive" if ka > 0 else "negative" if ka < 0 else "zero",
                    }
                )
            self._days[day] = events
            if len(self._days) > 3:
                self._days.popitem(last=False)
            return events

    def event(self, event_id):
        if re.fullmatch(re.escape(EVENT_FILE) + r":[1-9][0-9]{0,9}", event_id):
            if self.missing_partitions:
                raise DataNotReadyError("实况分区不完整，暂时无法按事件号检索。")
            with self._lock, closing(self.db.cursor()) as db:
                hit = db.execute(
                    "SELECT day FROM events WHERE id=? AND in_grid=1", [int(event_id.split(":")[1])]
                ).fetchone()
            if hit:
                return next(r for r in self.events(hit[0]) if r["event_id"] == event_id)
        raise ResourceNotFoundError("未找到该入格事件。")

    def weather(self, start: datetime, end: datetime, cell_id: int):
        with self._lock, closing(self.db.cursor()) as db:
            fields = ",".join(f"{key}::DOUBLE" for key in WEATHER)
            rows = db.execute(
                f"""SELECT "time"::TIMESTAMP,{fields} FROM weather_1h_2km
                WHERE cell_id=? AND "time"::TIMESTAMP>=? AND "time"::TIMESTAMP<?""",
                [cell_id, start, end],
            ).fetchall()
        return {ts: row for ts, *row in rows}

    def close(self):
        self._days.clear()
        self.db.close()
        shutil.rmtree(self._temp_dir, ignore_errors=True)
