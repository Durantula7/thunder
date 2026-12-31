"""Plain serializable dialogue state, separate from a graph run's transient data."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Protocol

Mode = Literal[
    "obs",
    "grid",
    "risk",
    "rank",
    "joint",
    "measures",
    "report",
    "capabilities",
    "refuse",
    "unknown",
]
PREDICTION = {"grid", "risk", "rank", "joint", "report"}


class Queries(Protocol):
    version: str

    def call(self, operation_id: str, **params: Any) -> dict: ...


@dataclass
class Task:
    intent: Mode = "unknown"
    line_id: str | None = None
    time: str | None = None
    day_hint: str | None = None
    clock_hint: str | None = None
    product: str | None = None
    head: int | None = None
    cell_id: int | None = None
    top_n: int | None = None
    start: str | None = None
    end: str | None = None
    hours: float = 1
    relative: bool = False
    before_frame: bool = False
    compare: bool = False
    level: str | None = None
    refresh_level: bool = False
    keywords: str | None = None
    default_window: bool = False
    explanation: bool = False
    scope_line: bool = False
    sources: dict[str, str] = field(default_factory=dict)

    @property
    def forecast(self) -> dict:
        return {"time": self.time, "product": self.product, "head": self.head}

    @property
    def requires_forecast(self) -> bool:
        return self.intent in PREDICTION or self.refresh_level

    def snapshot(self) -> dict:
        return asdict(self)


@dataclass
class Resolution:
    task: Task
    session: dict
    status: str | None = None
    note: str = ""

    def complete(self, success: bool, focus: dict | None) -> dict:
        """Only persist explicit parameters. Calculated facts never become slots."""
        saved = self.session
        if self.status:
            if self.status == "tool_error":
                saved["last_focus"] = None
            return saved
        t = self.task
        saved["pending"] = None
        if not success:
            saved["last_focus"] = None
            return saved
        c = saved["confirmed"]
        if t.intent not in {"unknown", "capabilities", "refuse"}:
            c["intent"] = t.intent
            if t.line_id or t.sources.get("line_id") == "all":
                c["line_id"] = t.line_id
            if t.requires_forecast:
                c.update(**t.forecast, default_window=t.default_window)
            if t.intent == "obs":
                c.update(start=t.start, end=t.end)
            c.setdefault("sources", {}).update(t.sources)
            # No raw transcript or computed risk values enter later model calls.
            compact = {
                k: v
                for k, v in t.snapshot().items()
                if k
                in (
                    "intent",
                    "line_id",
                    "product",
                    "head",
                    "start",
                    "end",
                    "time",
                    "cell_id",
                )
                and v is not None
            }
            saved["recent"] = [*saved.get("recent", []), compact][-3:]
        if focus:
            saved["last_focus"] = focus
        elif t.line_id != (saved.get("last_focus") or {}).get("line_id"):
            saved["last_focus"] = None
        return saved
