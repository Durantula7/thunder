"""Shared Multi-Agent state models, 4-tier session memory schemas, and FactLedger."""

from __future__ import annotations

import json
import re
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator

from thunder.application.evidence import conditions, public_record

_MEASURE_ID_RE = re.compile(r"\bM0\d{2}\b")
_REG_ID_RE = re.compile(r"\bR0\d{2}\b")
_VALID_LEVELS = frozenset({"red", "orange", "yellow", "blue"})


class SuggestionChip(BaseModel):
    label: str
    message: str
    attach_context: bool = False


class LongTermMemoryOp(BaseModel):
    kind: Literal["watchlist", "preference", "domain_note"]
    topic_key: str
    content: str
    line_ids: list[str] = Field(default_factory=list)
    importance: int = Field(default=3, ge=1, le=5)


class RecalledMemoryBundle(BaseModel):
    principal_id: str = "default"
    long_term: list[dict[str, Any]] = Field(default_factory=list)
    episodes: list[dict[str, Any]] = Field(default_factory=list)


class AnchorState(BaseModel):
    time_anchor: str | None = None
    frame_id: int | None = None
    product: Literal["near", "h1x24", "h3x8"] | None = None
    head: int | None = None
    default_window: bool = False
    last_obs_window: list[str] | None = None
    pending_negotiation: dict | None = None


class EntityBlackboard(BaseModel):
    version: str = ""
    frame_id: int | None = None
    focus_lines: list[str] = Field(default_factory=list)
    top_ranked_lines: list[str] = Field(default_factory=list)
    bottom_ranked_line: str | None = None
    lines_by_level: dict[str, list[str]] = Field(
        default_factory=lambda: {"red": [], "orange": [], "yellow": [], "blue": []}
    )
    line_levels: dict[str, str] = Field(default_factory=dict)
    hot_cells: list[int] = Field(default_factory=list)
    last_report_id: str | None = None


class TurnDigest(BaseModel):
    turn: int
    user: str
    intent: str
    scope: str = ""
    takeaway: str = ""


class DialogueDigest(BaseModel):
    rolling_summary: str = ""
    recent_turns: list[TurnDigest] = Field(default_factory=list)


class SessionMemoryV2(BaseModel):
    schema_version: int = 2
    context_version: str = ""
    confirmed: dict = Field(default_factory=dict)
    anchors: AnchorState = Field(default_factory=AnchorState)
    blackboard: EntityBlackboard = Field(default_factory=EntityBlackboard)
    dialogue_digest: DialogueDigest = Field(default_factory=DialogueDigest)


class SpecialistTask(BaseModel):
    specialist: Literal["obs_env", "forecast_risk", "action_report"]
    rationale: str
    goal: str
    suggested_args: dict = Field(default_factory=dict)

    @field_validator("rationale")
    @classmethod
    def _non_empty_rationale(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("rationale 不能为空")
        return cleaned


class OrchestrationPlan(BaseModel):
    route: Literal["dispatch", "clarify", "negotiate_window", "pure_refuse", "meta_chat"] = "dispatch"
    intent_label: str = "unknown"
    time_anchor: str | None = None
    obs_window: list[str] | None = None
    product: Literal["near", "h1x24", "h3x8"] = "near"
    head: int = 1
    default_window_applied: bool = False
    line_ids: list[str] = Field(default_factory=list)
    cell_ids: list[int] = Field(default_factory=list)
    refused_subclaims: list[str] = Field(default_factory=list)
    clarify_question: str = ""
    window_proposal: str = ""
    tasks: list[SpecialistTask] = Field(default_factory=list)


class FactEntry(BaseModel):
    evidence_id: str
    call_id: str
    trace_id: str = ""
    iteration: int = 1
    agent: str
    tool: str
    query: dict
    sources: list[str]
    summary: str
    data: dict
    model_version: str | None = None
    elapsed_ms: float = 0.0
    regulations: list[dict] = Field(default_factory=list)


class FactLedger:
    """Turn-scoped deterministic evidence store with canonical signature deduplication."""

    def __init__(self, version: str) -> None:
        self.version: str = version
        self.entries: list[FactEntry] = []
        self.line_levels: dict[str, str] = {}
        self.line_metrics: dict[str, dict] = {}
        self.allowed_measures: set[str] = set()
        self.allowed_regs: set[str] = set()
        self.trace_steps: list[dict] = []
        self.public_evidence: list[dict] = []
        self.raw_calls: list[dict] = []
        self.draft_report: dict | None = None
        self._cache: dict[str, FactEntry] = {}

    @staticmethod
    def canonical_key(tool: str, args: dict) -> str:
        normalized = {k: v for k, v in (args or {}).items() if v is not None}
        payload = json.dumps(
            normalized,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return f"{tool}:{payload}"

    def find_cached(self, tool: str, args: dict) -> FactEntry | None:
        return self._cache.get(self.canonical_key(tool, args))

    def _next_evidence_id(self) -> str:
        used = {e.evidence_id for e in self.entries} | {
            str(ev.get("id", "")) for ev in self.public_evidence if isinstance(ev, dict)
        }
        idx = len(self.entries) + 1
        while f"E{idx}" in used:
            idx += 1
        return f"E{idx}"

    def _harvest_lines(self, data: dict) -> None:
        if not isinstance(data, dict):
            return
        candidates: list[dict] = []
        for list_key in ("rank", "items", "lines"):
            rows = data.get(list_key)
            if isinstance(rows, list):
                for elem in rows:
                    if isinstance(elem, dict):
                        candidates.append(elem)
        if isinstance(data.get("risk"), dict):
            candidates.append(data["risk"])
        if isinstance(data.get("line_id"), str) and "risk_level" in data:
            candidates.append(data)

        for row in candidates:
            lid = row.get("line_id")
            lvl = row.get("risk_level")
            if isinstance(lid, str) and isinstance(lvl, str) and lvl in _VALID_LEVELS:
                self.line_levels[lid] = lvl
                self.line_metrics.setdefault(lid, {}).update(row)
            elif isinstance(row.get("risk"), dict):
                sub = row["risk"]
                sub_lid = sub.get("line_id") or (lid if isinstance(lid, str) else data.get("line_id"))
                sub_lvl = sub.get("risk_level")
                if isinstance(sub_lid, str) and isinstance(sub_lvl, str) and sub_lvl in _VALID_LEVELS:
                    if sub_lid not in self.line_levels:
                        self.line_levels[sub_lid] = sub_lvl
                    self.line_metrics.setdefault(sub_lid, {}).update(sub)
            elif isinstance(lid, str):
                self.line_metrics.setdefault(lid, {}).update(row)

    def _harvest_measures_and_regs(self, obj: Any) -> None:
        if isinstance(obj, dict):
            mid = obj.get("measure_id")
            if isinstance(mid, str) and mid and mid != "M006":
                self.allowed_measures.add(mid)
            rid = obj.get("reg_id")
            if isinstance(rid, str) and rid:
                self.allowed_regs.add(rid)
            rids = obj.get("reg_ids")
            if isinstance(rids, list):
                for item in rids:
                    if isinstance(item, str) and item:
                        self.allowed_regs.add(item)
            for val in obj.values():
                if isinstance(val, (dict, list)):
                    self._harvest_measures_and_regs(val)
        elif isinstance(obj, list):
            for elem in obj:
                if isinstance(elem, (dict, list)):
                    self._harvest_measures_and_regs(elem)

    def register(
        self,
        *,
        tool: str,
        agent: str,
        query: dict,
        sources: list[str],
        summary: str,
        data: dict,
        iteration: int = 1,
        trace_id: str = "",
        call_id: str = "",
        elapsed_ms: float = 0.0,
        model_version: str | None = None,
        regulations: list[dict] | None = None,
        draft_report: dict | None = None,
        query_summary: str | None = None,
    ) -> FactEntry:
        cid = call_id or uuid4().hex
        evidence_id = self._next_evidence_id()
        resolved_model = model_version
        if resolved_model is None and isinstance(data, dict) and isinstance(data.get("model_version"), str):
            resolved_model = data["model_version"]

        regs_list: list[dict] = []
        if regulations is not None:
            regs_list = [r for r in regulations if isinstance(r, dict)]
        elif isinstance(data, dict) and isinstance(data.get("regulations"), list):
            regs_list = [r for r in data["regulations"] if isinstance(r, dict)]

        entry = FactEntry(
            evidence_id=evidence_id,
            call_id=cid,
            trace_id=trace_id,
            iteration=iteration,
            agent=agent,
            tool=tool,
            query=dict(query),
            sources=list(sources),
            summary=summary,
            data=data if isinstance(data, dict) else {},
            model_version=resolved_model,
            elapsed_ms=round(float(elapsed_ms), 3),
            regulations=regs_list,
        )
        self.entries.append(entry)
        self._cache[self.canonical_key(tool, query)] = entry

        self._harvest_lines(entry.data)
        self._harvest_measures_and_regs(entry.data)
        self._harvest_measures_and_regs(regs_list)

        q_summary = (query_summary if query_summary is not None else conditions(query))[:600]
        self.trace_steps.append(
            {
                "iteration": iteration,
                "agent": agent,
                "tool": tool,
                "query_summary": q_summary,
                "ok": True,
                "summary": summary[:1200],
                "elapsed_ms": entry.elapsed_ms,
                "sources": list(sources),
                "error": None,
            }
        )

        ev_item = public_record(
            evidence_id,
            cid,
            trace_id,
            self.version,
            tool,
            query,
            list(sources),
            summary,
            resolved_model,
        )
        ev_item["query_summary"] = q_summary
        reg_refs = [
            {"reg_id": str(r["reg_id"]), "title": str(r.get("title", "")), "code": str(r.get("code", ""))}
            for r in regs_list
            if r.get("reg_id")
        ]
        if reg_refs:
            ev_item["reg_ids"] = sorted({r["reg_id"] for r in reg_refs})
            ev_item["regulations"] = reg_refs

        if draft_report is not None:
            self.draft_report = draft_report
            draft_ev = draft_report.get("evidence")
            if isinstance(draft_ev, list) and draft_ev:
                self.public_evidence.extend(draft_ev)
                self._harvest_measures_and_regs(draft_ev)
            else:
                self.public_evidence.append(ev_item)
            md = draft_report.get("markdown")
            if isinstance(md, str):
                for mid in _MEASURE_ID_RE.findall(md):
                    if mid != "M006":
                        self.allowed_measures.add(mid)
                for rid in _REG_ID_RE.findall(md):
                    self.allowed_regs.add(rid)
        else:
            self.public_evidence.append(ev_item)

        self.raw_calls.append(
            {
                "call_id": cid,
                "evidence_id": evidence_id,
                "iteration": iteration,
                "agent": agent,
                "tool": tool,
                "query": dict(query),
                "result": {
                    "ok": True,
                    "tool": tool,
                    "query": dict(query),
                    "data": entry.data,
                    "sources": list(sources),
                    "summary": summary[:1200],
                },
                "elapsed_ms": entry.elapsed_ms,
            }
        )
        return entry
