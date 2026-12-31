"""Derive permissions from the current task. A planner can never widen them."""

from __future__ import annotations

from dataclasses import dataclass

from langchain_core.messages import AIMessage

from thunder.application.evidence import previous_hour
from thunder.exceptions import ToolInputError

from .state import Task
from .tools import TOOLS, normalize


@dataclass(frozen=True)
class Step:
    name: str
    queries: tuple[dict, ...]
    forced: bool = False

    @property
    def role(self) -> str:
        return TOOLS[self.name].role


def steps(task: Task, observed: list[dict]) -> list[Step]:
    """Construct minimum required work. Evidence-dependent arguments are resolved just in time."""
    t = task
    n = t.top_n
    line = {"line_id": t.line_id} if t.line_id else {}
    f = t.forecast
    result = []

    def add(name: str, *queries: dict, forced=False):
        result.append(Step(name, tuple(queries), forced))

    if t.intent in ("capabilities", "refuse", "report"):
        add("get_data_capabilities", {}, forced=True)
    if t.intent == "obs":
        interval = {
            "start_time": t.start,
            "end_time": t.end,
            "top_n": 10 if n is None else n,
        }
        pair = (
            (interval, {**interval, **line}) if t.compare else ({**interval, **line},)
        )
        add("query_lightning", *pair)
    if t.intent == "joint":
        add("query_lightning", {**previous_hour(f), **line}, forced=True)
    if t.intent in ("joint", "risk") or t.refresh_level:
        add(
            "assess_line_risk",
            {**f, **line},
            forced=t.intent == "joint" or t.refresh_level,
        )
    if t.intent in ("joint", "grid"):
        cell = {"cell_id": t.cell_id} if t.cell_id is not None else {}
        add(
            "query_grid_probability",
            {**f, **line, **cell, "top_n": 10 if n is None else n},
            forced=t.intent == "joint",
        )
    if t.intent == "rank":
        add(
            "rank_risk_lines",
            {**f, "top_n": 10 if t.line_id else (5 if n is None else n)},
        )
    if t.intent == "report":
        add("build_report", {**f, "top_n": 5 if n is None else n})
    if t.intent == "measures":
        p = {**line, "top_k": 5 if n is None else n}
        if t.keywords:
            p["query"] = t.keywords
        if t.refresh_level and observed:
            p["risk_level"] = observed[0]["result"]["data"]["risk_level"]
        elif t.level:
            p["risk_level"] = t.level
        add("search_measures", p)
    return result


def authorize(message: AIMessage, step: Step | None, seen_ids: set[str]) -> list[dict]:
    """Check the complete batch before dispatching even one of its members."""
    calls = message.tool_calls
    if (
        not step
        or message.invalid_tool_calls
        or len(calls) != len(step.queries)
        or len(calls) > 2
    ):
        raise ToolInputError("工具批次与本步授权不符，未执行该批次。")
    safe = []
    for call, expected in zip(calls, step.queries):
        key = call.get("id")
        if not key or key in seen_ids or len(key) > 120 or call["name"] != step.name:
            raise ToolInputError("工具不在本步白名单或调用编号重复，未执行该批次。")
        seen_ids.add(key)
        actual = normalize(step.name, call["args"])
        if actual != normalize(step.name, expected):
            raise ToolInputError("工具参数与已确认条件不符，未执行该批次。")
        safe.append({"id": key, "name": step.name, "args": actual})
    return safe
