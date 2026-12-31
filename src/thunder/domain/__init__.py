"""Calculations shared by HTTP, CLI, reports and agent tools."""

from __future__ import annotations

from math import isfinite

from thunder.exceptions import ThunderError


def valid(condition, detail: str) -> None:
    if not condition:
        raise ThunderError(detail, code="INVALID_INPUT", status_code=422)


def checked_number(name, value, lo=0, hi=None):
    valid(
        type(value) in (float, int) and isfinite(value) and value >= lo and (hi is None or value <= hi),
        f"{name} 须为 {lo} 至 {hi} 的有限数。" if hi is not None else f"{name} 须为不小于 {lo} 的有限数。",
    )
    return value


def checked_int(name, value, lo=0, hi=None):
    valid(type(value) is int, f"{name} 须为整数。")
    return checked_number(name, value, lo, hi)


def page(rows, offset=0, limit=100):
    checked_int("offset", offset)
    checked_int("limit", limit, 1, 500)
    end = offset + limit
    return {"items": rows[offset:end], "total": len(rows), "next_offset": end if end < len(rows) else None}
