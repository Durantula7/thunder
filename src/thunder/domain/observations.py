"""Exact half-open observation queries. Only the buckets, never events, are rounded."""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from operator import itemgetter

from thunder.config import TIME_MAX_EXCLUSIVE, TIME_ORIGIN
from thunder.data.observations import WEATHER
from thunder.domain import checked_int, checked_number, page, valid
from thunder.grid_utils import parse_event_time

FRAME = timedelta(minutes=15)


def span(start, end, max_hours=24):
    start, end = parse_event_time(start), parse_event_time(end)
    valid(TIME_ORIGIN <= start < end <= TIME_MAX_EXCLUSIVE, "须在 2026 年 6 月内，截止时间须晚于开始时间。")
    valid(end - start <= timedelta(hours=max_hours), f"单次查询最长 {max_hours} 小时。")
    return start, end


def iso(dt):
    return dt.isoformat(timespec="milliseconds" if dt.microsecond else "seconds")


@dataclass(frozen=True)
class ObservationQuery:
    start: datetime
    end: datetime
    line_id: str | None = None
    cell_id: int | None = None
    polarity: str = "all"
    min_abs_ka: float = 0
    max_abs_ka: float | None = None

    def select(self, store):
        valid(
            self.polarity in ("all", "positive", "negative", "zero"),
            "极性须为 all、positive、negative 或 zero。",
        )
        checked_number("min_abs_ka", self.min_abs_ka)
        if self.max_abs_ka is not None:
            checked_number("max_abs_ka", self.max_abs_ka, self.min_abs_ka)
        cells = store.atlas.scope(self.line_id, self.cell_id)
        start = self.start.date()
        last = (self.end - timedelta(microseconds=1)).date()
        rows = store.events(start)
        if start != last:
            rows = rows + store.events(last)
        left = bisect_left(
            rows,
            self.start.isoformat(timespec="microseconds")
            if self.start.microsecond % 1000
            else iso(self.start),
            key=itemgetter("time"),
        )
        right = bisect_left(
            rows,
            self.end.isoformat(timespec="microseconds") if self.end.microsecond % 1000 else iso(self.end),
            key=itemgetter("time"),
        )
        rows = rows if left == 0 and right == len(rows) else rows[left:right]
        if cells is None and not self.min_abs_ka and self.max_abs_ka is None and self.polarity == "all":
            return rows
        return [
            r
            for r in rows
            if (cells is None or r["cell_id"] in cells)
            and (self.polarity == "all" or self.polarity == r["polarity"])
            and abs(r["current_ka"]) >= self.min_abs_ka
            and (self.max_abs_ka is None or abs(r["current_ka"]) <= self.max_abs_ka)
        ]


def _stats(rows):
    pos = [r["current_ka"] for r in rows if r["current_ka"] > 0]
    neg = [-r["current_ka"] for r in rows if r["current_ka"] < 0]
    return {
        "positive": len(pos),
        "negative": len(neg),
        "max_abs_ka": max((abs(r["current_ka"]) for r in rows), default=None),
        "positive_max_abs_ka": max(pos, default=None),
        "negative_max_abs_ka": max(neg, default=None),
    }


def _summary(rows):
    stats = _stats(rows)
    return dict(
        total_strokes=len(rows),
        active_cells=len({r["cell_id"] for r in rows}),
        zero=len(rows) - stats["positive"] - stats["negative"],
        **stats,
    )


def observations(store, start, end, points=0, **filters):
    query = ObservationQuery(*span(start, end), **filters)
    checked_int("points", points, 0, 1)
    first = TIME_ORIGIN + FRAME * ((query.start - TIME_ORIGIN) // FRAME)
    valid(not points or query.end <= first + FRAME, "points=1 只支持同一 15 分钟帧。")
    rows = query.select(store)
    by_cell = defaultdict(list)
    frames = []
    i = 0
    while first < query.end:
        until = (first + FRAME).isoformat()
        j = bisect_left(rows, until, lo=i, key=itemgetter("time"))
        frames.append(dict(frame_time=first.isoformat(), **_summary(rows[i:j])))
        first += FRAME
        i = j
    for r in rows:
        by_cell[r["cell_id"]].append(r)
    cells = [dict(cell_id=c, count=len(items), **_stats(items)) for c, items in by_cell.items()]
    cells.sort(key=lambda v: (-v["count"], v["cell_id"]))
    return dict(
        start=iso(query.start),
        end=iso(query.end),
        line_id=query.line_id,
        frames=frames,
        cells=cells,
        points=[r.copy() for r in rows] if points else [],
        **_summary(rows),
    )


def events(store, start, end, offset=0, limit=100, **filters):
    query = ObservationQuery(*span(start, end), **filters)
    result = page(query.select(store), offset, limit)
    result["items"] = [r.copy() for r in result["items"]]
    return result


def weather(store, start, end, cell_id, offset=0, limit=100):
    checked_int("cell_id", cell_id, 0, 4614)
    start, end = span(start, end, 720)
    hour = timedelta(hours=1)
    stamp = start.replace(minute=0, second=0, microsecond=0)
    if stamp < start:
        stamp += hour
    data = store.weather(start, end, cell_id)
    rows = []
    while stamp < end:
        values = dict(zip(WEATHER, data.get(stamp, [None] * 5)))
        rows.append(
            dict(
                time=iso(stamp),
                cell_id=cell_id,
                **values,
                missing_fields=[k for k, v in values.items() if v is None],
            )
        )
        stamp += hour
    return page(rows, offset, limit)
