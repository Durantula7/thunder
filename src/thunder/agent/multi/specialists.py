"""Autonomous ReAct Specialist Subgraphs with strict unidirectional Causal-DAG peer consultation."""

from __future__ import annotations

import asyncio
import inspect
import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, TypedDict
from uuid import uuid4

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from .state import FactLedger, OrchestrationPlan, SpecialistTask
from .tools_v2 import ALL_V2_TOOLS, SPECIALIST_TOOLS, execute_v2_tool

ALLOWED_PEER_EDGES: dict[str, frozenset[str]] = {
    "action_report": frozenset({"forecast_risk", "obs_env"}),
    "forecast_risk": frozenset({"obs_env"}),
    "obs_env": frozenset(),
}

MAX_SPECIALIST_STEPS = 3
MAX_PEER_CONSULTATIONS = 2
MAX_TOTAL_TOOL_CALLS = 8
MAX_WAVES = 2

_NO_REPORT_RE = re.compile(
    r"(?:不(?:要|用|必|想|需要)?|别|取消|停止|拒绝|禁止|如何|怎么|怎样|查看|回看|之前|上次|过去|历史).{0,16}(?:报告|简报)"
)
_EXPLICIT_REPORT_RE = re.compile(
    r"(?:生成|编制|撰写|制作|出具|起草|写一份?|做一份?|出一份?|给我一份?).{0,18}(?:预警)?(?:报告|简报)"
    r"|(?:预警报告|研判报告)"
)


def allow_report_compilation(user_message: str) -> bool:
    if not user_message:
        return False
    if _NO_REPORT_RE.search(user_message):
        return False
    return bool(_EXPLICIT_REPORT_RE.search(user_message))


async def emit_event(emit: Callable[[dict[str, Any]], Any] | None, event: str, data: dict[str, Any]) -> None:
    if emit is None:
        return
    res = emit({"event": event, "data": data})
    if inspect.isawaitable(res):
        await res


class ConsultPeerArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_specialist: Literal["obs_env", "forecast_risk"]
    rationale: str = Field(min_length=1)
    question: str = Field(min_length=1)
    line_ids: list[str] | None = None
    time: str | None = None

    @field_validator("rationale", "question")
    @classmethod
    def _non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("rationale 与 question 均不能为空")
        return cleaned


@dataclass
class TurnRuntimeContext:
    q: Any
    model: Any
    ledger: FactLedger
    plan: OrchestrationPlan
    user_message: str
    trace_id: str
    until: float
    emit: Callable[[dict[str, Any]], Any] | None = None
    max_tool_calls: int = MAX_TOTAL_TOOL_CALLS
    model_semaphore: asyncio.Semaphore = field(default_factory=lambda: asyncio.Semaphore(3))
    ledger_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    wave: int = 1
    model_calls: int = 0
    tool_calls: int = 0
    peer_consultations: int = 0
    agents_invoked: list[str] = field(default_factory=list)
    co_dispatched_roles: set[str] = field(default_factory=set)
    tool_errors: list[str] = field(default_factory=list)

    def remaining(self, cap: float = 45.0) -> float:
        left = self.until - time.monotonic()
        if left <= 0:
            raise TimeoutError("研判执行已超出截止时间。")
        return min(left, cap)

    def record_agent(self, agent_name: str) -> None:
        if agent_name and agent_name not in self.agents_invoked:
            self.agents_invoked.append(agent_name)

    async def invoke_llm(self, runnable: Any, messages: list[BaseMessage], cap: float = 45.0) -> AIMessage:
        timeout_s = self.remaining(cap)
        async with self.model_semaphore:
            timeout_s = self.remaining(cap)
            self.model_calls += 1
            reply = await asyncio.wait_for(runnable.ainvoke(messages), timeout=timeout_s)
        if not isinstance(reply, AIMessage):
            raise TypeError("大模型返回消息类型不合法。")
        return reply


SPECIALIST_SYSTEM_PROMPTS: dict[str, str] = {
    "obs_env": """[ROLE:SPECIALIST:obs_env]
你是实况与气象监测智能体（ObservationAgent，上游客观感知层，因果 DAG 出度为 0）。
职责边界：
1. 调用 `query_lightning_activity` 查询 `[start_time, end_time)` 左闭右开区间内全域、指定线路走廊或单格的落雷实况（支持 `polarity` 正/负闪与 `min_abs_ka` 强雷电流过滤；若需对比全域与单线走廊，可在同一轮并行发起两次工具调用）。
2. 调用 `query_corridor_weather` 聚合线路走廊或单格的小时气象 5 要素均值/极值与缺测率（100% 缺测要素为 `null`，严禁补 0）。
3. 按需直调公共基础资料工具 `lookup_line_profile`（台账与走廊覆盖网格）、`query_line_fault_history`（历史雷击故障明细）。
4. 每次最多执行 3 步工具调用；取证完毕后立即简明总结已获取的客观证据编号，严禁编造任何未查数字。""",
    "forecast_risk": """[ROLE:SPECIALIST:forecast_risk]
你是预测与风险推演智能体（RiskAssessmentAgent，中游量化归因层）。
职责边界：
1. 单线深剖或多线同帧横向对比：调用 `assess_lines_risk`（多条线路请一次性放入 `line_ids` 批量调用，严禁拆成多次循环！若同时需要格点概率 `query_grid_forecast` 或历史故障 `query_line_fault_history`，请在同一轮并行发出 `tool_calls`，1 步到位！注意：风险颜色等级严格由未舍入原分 `raw_risk_score` 决定，例如 `0.49996` 展示为 `0.5000` 但未达 `0.50`，仍定为橙色 `orange`）。
2. 全网 10 线排序与红/橙/黄/蓝分布：调用 `rank_all_lines`。
3. 格点校准后未平滑概率与热点格：调用 `query_grid_forecast`。
4. 连续多帧风险升降走势（`mode="frames"`）或单帧多预报头峰值概览（`mode="leads"`，不倾倒 24h 逐时明细）：调用 `query_risk_trajectory`。
5. 历史起报帧事后校验复盘（TP/FP/FN、POD/FAR/CSI，仅作事后复盘）：调用 `diagnose_forecast_verification`。
6. 静态台账、历史故障、结构化防雷措施表请直接调用本智能体直属工具（`lookup_line_profile`、`query_line_fault_history`、`lookup_measures_and_regulations`）；若同波已有 `obs_env` 并行执行，严禁再对其发起 `consult_peer_specialist`。""",
    "action_report": """[ROLE:SPECIALIST:action_report]
你是运维处置与报告智能体（ActionAndReportAgent，下游对策成文层）。
职责边界：
1. 检索 10 kV 适用防雷措施与关联规程索引：调用 1 次 `lookup_measures_and_regulations` 即可（工具已自动剔除 35 kV `M006` 并**完整附带所有关联 `R001~R008` 规程详情**，严禁为已返回的 `reg_ids` 再次循环调用 `lookup_measures_and_regulations(reg_id=...)`！）。若用户明确指定了搜索关键词（如关键词“XXX”），请原样传入 `query="XXX"`，若返回空结果请直接如实汇报无匹配，切勿去掉关键词强行扩写！
2. 若需按线路当前风险等级匹配措施，而下方【共享事实账本】尚无目标线路在该时刻的风险定级，请先调用 `consult_peer_specialist(target_specialist="forecast_risk", rationale=..., question=...)` 单向协查定级，再调用 1 次 `lookup_measures_and_regulations` 完成匹配。
3. **当用户明确要求生成/编制正式雷电预警报告或简报时**：直接且仅调用 1 次 `compile_warning_report`（未指定条数时保持默认 `top_n=5`；该工具内部已自包含 E1~E5 全部实况、预测、排行与措施证据，无需再调用任何其他工具或协查！）；日常措施咨询严禁调用 `compile_warning_report`。""",
}


def consult_peer_tool_definition(caller_role: str) -> dict[str, Any] | None:
    allowed_targets = sorted(ALLOWED_PEER_EDGES.get(caller_role, frozenset()))
    if not allowed_targets:
        return None
    return {
        "type": "function",
        "function": {
            "name": "consult_peer_specialist",
            "description": (
                "向单向因果 DAG 上游专家发起动态协查。仅当共享事实账本缺少上游动态实况/气象或风险定级时使用；"
                "静态台账、历史故障与措施表请直调只读工具。"
            ),
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "required": ["target_specialist", "rationale", "question"],
                "properties": {
                    "target_specialist": {
                        "type": "string",
                        "enum": allowed_targets,
                        "description": "上游目标专家角色名。",
                    },
                    "rationale": {
                        "type": "string",
                        "minLength": 1,
                        "description": "必填：说明当前缺少哪项上游动态证据、为何必须发起跨智能体协查。",
                    },
                    "question": {
                        "type": "string",
                        "minLength": 1,
                        "description": "向目标上游专家提出的具体协查问题。",
                    },
                    "line_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "可选：目标线路编号列表（FDR-01..FDR-10）。",
                    },
                    "time": {
                        "type": "string",
                        "description": "可选：目标 ISO 时间锚点（2026-06 内）。",
                    },
                },
            },
        },
    }


def tools_for_specialist(role: str, consultation_depth: int = 0) -> list[dict[str, Any]]:
    """Return bound OpenAI tool definitions enforcing ALLOWED_PEER_EDGES and consultation_depth."""
    if role not in SPECIALIST_TOOLS:
        raise ValueError(f"未知专家角色：{role}")

    defs: list[dict[str, Any]] = []
    for name in SPECIALIST_TOOLS[role]:
        if consultation_depth >= 1 and name == "compile_warning_report":
            continue
        defs.append(ALL_V2_TOOLS[name].definition())

    if consultation_depth == 0:
        peer_def = consult_peer_tool_definition(role)
        if peer_def is not None:
            defs.append(peer_def)

    return defs


def format_ledger_digest_for_specialist(ledger: FactLedger) -> str:
    if not ledger.entries:
        return "（当前共享事实账本为空，尚未执行任何工具查询）"
    lines = []
    for entry in ledger.entries:
        lines.append(f"- [{entry.evidence_id}] {entry.tool}({json.dumps(entry.query, ensure_ascii=False)}): {entry.summary}")
    if ledger.line_levels:
        lvls = ", ".join(f"{k}={v}" for k, v in sorted(ledger.line_levels.items()))
        lines.append(f"- 已核定线路风险等级：{lvls}")
    return "\n".join(lines)


def build_specialist_brief(
    ctx: TurnRuntimeContext,
    task: SpecialistTask,
    *,
    consultation_depth: int = 0,
    caller_role: str | None = None,
) -> str:
    plan = ctx.plan
    scope_parts: list[str] = [f"数据版本：{ctx.q.version}"]
    if plan.time_anchor:
        scope_parts.append(f"时间锚点：{plan.time_anchor}（产品 {plan.product}/{plan.head}）")
    if plan.obs_window and len(plan.obs_window) == 2:
        scope_parts.append(f"实况/气象时间窗：[{plan.obs_window[0]}, {plan.obs_window[1]})")
    if plan.line_ids:
        scope_parts.append(f"关联线路：{', '.join(plan.line_ids)}")
    if plan.cell_ids:
        scope_parts.append(f"关联格点：{', '.join(map(str, plan.cell_ids))}")
    if task.suggested_args:
        scope_parts.append(f"建议参数参考：{json.dumps(task.suggested_args, ensure_ascii=False)}")
    peers_running = sorted(r for r in ctx.co_dispatched_roles if r != task.specialist)
    if peers_running and consultation_depth == 0:
        scope_parts.append(f"同波已并行调度的专家：{', '.join(peers_running)}（正在同步取证，请勿对其重复发起协查）")

    header = (
        f"【单向协查请求（来自 {caller_role}，depth={consultation_depth}）】"
        if consultation_depth >= 1 and caller_role
        else f"【总控派单任务（第 {ctx.wave} 波）】"
    )
    return (
        f"{header}\n"
        f"- 原始用户问题：{ctx.user_message}\n"
        f"- 调度理由（rationale）：{task.rationale}\n"
        f"- 本智能体任务目标：{task.goal}\n"
        f"- 已解析上下文条件：{'；'.join(scope_parts)}\n\n"
        f"【共享事实账本（已查证据请直接复用，切勿重复查询相同参数）】\n"
        f"{format_ledger_digest_for_specialist(ctx.ledger)}"
    )


def _sanitize_llm_tool_args(tool_name: str, raw_args: Any) -> dict[str, Any]:
    if not isinstance(raw_args, dict):
        return {}
    cleaned = {k: v for k, v in raw_args.items() if v is not None}
    if tool_name in ("assess_lines_risk", "query_line_fault_history", "lookup_line_profile"):
        if isinstance(cleaned.get("line_ids"), str):
            cleaned["line_ids"] = [cleaned["line_ids"]]
        elif "line_ids" not in cleaned and isinstance(cleaned.get("line_id"), str):
            cleaned["line_ids"] = [cleaned.pop("line_id")]
    return cleaned


def _compact_tool_payload(out: dict[str, Any]) -> str:
    res = out.get("result") or {}
    if not res.get("ok"):
        return json.dumps(
            {"ok": False, "tool": out.get("tool"), "error": res.get("error", "工具调用失败")},
            ensure_ascii=False,
        )
    data = res.get("data") if isinstance(res.get("data"), dict) else {}
    highlights: dict[str, Any] = {}
    for k in (
        "frame_time",
        "frame_id",
        "product",
        "head",
        "total_strokes",
        "active_cells",
        "level_distribution",
        "lines_by_level",
        "report_id",
        "reg_ids",
    ):
        if k in data:
            highlights[k] = data[k]
    if isinstance(data.get("items"), list) and out.get("tool") in (
        "assess_lines_risk",
        "lookup_measures_and_regulations",
    ):
        compact_items = []
        for row in data["items"][:10]:
            if not isinstance(row, dict):
                continue
            if "raw_risk_score" in row:
                compact_items.append(
                    {
                        "line_id": row.get("line_id"),
                        "raw_risk_score": row.get("raw_risk_score"),
                        "risk_score": row.get("risk_score"),
                        "risk_level": row.get("risk_level"),
                        "exposed_towers": row.get("exposed_towers"),
                        "tower_count": row.get("tower_count"),
                    }
                )
            elif "measure_id" in row:
                compact_items.append(
                    {
                        "measure_id": row.get("measure_id"),
                        "category": row.get("category"),
                        "citation": row.get("citation"),
                        "reg_ids": row.get("reg_ids"),
                    }
                )
        if compact_items:
            highlights["items"] = compact_items
    if isinstance(data.get("regulations"), list) and data["regulations"]:
        highlights["regulations"] = [
            {"reg_id": r.get("reg_id"), "code": r.get("code"), "title": r.get("title")}
            for r in data["regulations"][:8]
            if isinstance(r, dict)
        ]

    payload = {
        "ok": True,
        "evidence_id": out.get("evidence_id"),
        "deduplicated": bool(out.get("deduplicated")),
        "tool": out.get("tool"),
        "summary": res.get("summary", ""),
        "highlights": highlights,
    }
    return json.dumps(payload, ensure_ascii=False)[:1350]


class SpecialistGraphState(TypedDict):
    ctx: TurnRuntimeContext
    role: str
    agent_tag: str
    consultation_depth: int
    rationale: str
    messages: list[BaseMessage]
    step_count: int
    pending_calls: list[dict[str, Any]]
    final_summary: str


def _compile_specialist_subgraph(role: str, graph_name: str):
    async def reason_node(state: SpecialistGraphState) -> dict[str, Any]:
        ctx = state["ctx"]
        depth = state["consultation_depth"]
        tool_defs = tools_for_specialist(role, depth)
        bound_model = ctx.model.bind_tools(tool_defs) if tool_defs else ctx.model
        ai_msg = await ctx.invoke_llm(bound_model, state["messages"])
        calls = list(ai_msg.tool_calls or [])
        if calls:
            return {
                "messages": [*state["messages"], ai_msg],
                "pending_calls": calls,
            }
        summary = ai_msg.content if isinstance(ai_msg.content, str) else json.dumps(ai_msg.content, ensure_ascii=False)
        return {
            "messages": [*state["messages"], ai_msg],
            "pending_calls": [],
            "final_summary": summary.strip()[:800],
        }

    async def act_node(state: SpecialistGraphState) -> dict[str, Any]:
        ctx = state["ctx"]
        depth = state["consultation_depth"]
        agent_tag = state["agent_tag"]
        active_rationale = state["rationale"]
        next_step = state["step_count"] + 1
        tool_messages: list[ToolMessage] = []

        for raw_call in state["pending_calls"]:
            call_id = str(raw_call.get("id") or f"call_{uuid4().hex[:10]}")
            tool_name = str(raw_call.get("name") or "")
            raw_args = raw_call.get("args") or {}

            if tool_name == "consult_peer_specialist":
                msg = await _handle_peer_consultation(
                    ctx=ctx,
                    caller_role=role,
                    consultation_depth=depth,
                    call_id=call_id,
                    raw_args=raw_args,
                )
                tool_messages.append(msg)
                continue

            if depth >= 1 and tool_name == "compile_warning_report":
                err_payload = json.dumps(
                    {
                        "ok": False,
                        "tool": tool_name,
                        "error": "单向因果 DAG 约束：被协查子图（consultation_depth>=1）禁止生成五段式预警报告。",
                    },
                    ensure_ascii=False,
                )
                tool_messages.append(ToolMessage(content=err_payload, name=tool_name, tool_call_id=call_id))
                continue

            if tool_name == "compile_warning_report" and not allow_report_compilation(ctx.user_message):
                err_payload = json.dumps(
                    {
                        "ok": False,
                        "tool": tool_name,
                        "error": "用户未明确要求编制正式预警报告，日常防雷建议请调用 lookup_measures_and_regulations。",
                    },
                    ensure_ascii=False,
                )
                tool_messages.append(ToolMessage(content=err_payload, name=tool_name, tool_call_id=call_id))
                continue

            clean_args = _sanitize_llm_tool_args(tool_name, raw_args)
            timeout_s = ctx.remaining(8.0 if tool_name == "compile_warning_report" else 5.0)

            async with ctx.ledger_lock:
                if ctx.tool_calls >= ctx.max_tool_calls and ctx.ledger.find_cached(tool_name, clean_args) is None:
                    err_payload = json.dumps(
                        {
                            "ok": False,
                            "tool": tool_name,
                            "error": f"已达单轮工具调用上限（{ctx.max_tool_calls} 次），请基于已有证据完成总结。",
                        },
                        ensure_ascii=False,
                    )
                    tool_messages.append(ToolMessage(content=err_payload, name=tool_name, tool_call_id=call_id))
                    continue

                out = await asyncio.wait_for(
                    asyncio.to_thread(
                        execute_v2_tool,
                        ctx.q,
                        ctx.ledger,
                        agent_name=agent_tag,
                        iteration=ctx.wave,
                        tool_name=tool_name,
                        args=clean_args,
                        trace_id=ctx.trace_id,
                        call_id=call_id,
                        rationale=active_rationale,
                    ),
                    timeout=timeout_s,
                )
                is_ok = bool(out["result"].get("ok"))
                is_dedup = bool(out.get("deduplicated"))
                if not is_dedup:
                    ctx.tool_calls += 1
                if not is_ok:
                    ctx.tool_errors.append(str(out["result"].get("error") or "工具执行失败"))

            res = out["result"]
            q_sum = (
                ctx.ledger.trace_steps[-1]["query_summary"]
                if (is_ok and not is_dedup and ctx.ledger.trace_steps)
                else json.dumps(out.get("query") or clean_args, ensure_ascii=False)[:300]
            )
            await emit_event(
                ctx.emit,
                "tool_step",
                {
                    "iteration": ctx.wave,
                    "agent": agent_tag,
                    "tool": tool_name,
                    "query_summary": q_sum,
                    "ok": is_ok,
                    "summary": res.get("summary", res.get("error", "")),
                    "elapsed_ms": float(out.get("elapsed_ms", 0.0)),
                    "sources": list(res.get("sources") or []),
                    "error": res.get("error"),
                    "deduplicated": is_dedup,
                },
            )
            tool_messages.append(
                ToolMessage(
                    content=_compact_tool_payload(out),
                    name=tool_name,
                    tool_call_id=call_id,
                )
            )

        return {
            "messages": [*state["messages"], *tool_messages],
            "step_count": next_step,
            "pending_calls": [],
        }

    graph = StateGraph(SpecialistGraphState)
    graph.add_node("reason", reason_node)
    graph.add_node("act", act_node)
    graph.add_edge(START, "reason")
    graph.add_conditional_edges(
        "reason",
        lambda s: "act" if s.get("pending_calls") else END,
    )
    graph.add_conditional_edges(
        "act",
        lambda s: END if s.get("step_count", 0) >= MAX_SPECIALIST_STEPS else "reason",
    )
    return graph.compile(name=graph_name)


ObservationAgent = _compile_specialist_subgraph("obs_env", "ObservationAgent")
RiskAssessmentAgent = _compile_specialist_subgraph("forecast_risk", "RiskAssessmentAgent")
ActionAndReportAgent = _compile_specialist_subgraph("action_report", "ActionAndReportAgent")

SPECIALIST_SUBGRAPHS: dict[str, Any] = {
    "obs_env": ObservationAgent,
    "forecast_risk": RiskAssessmentAgent,
    "action_report": ActionAndReportAgent,
}


async def _handle_peer_consultation(
    *,
    ctx: TurnRuntimeContext,
    caller_role: str,
    consultation_depth: int,
    call_id: str,
    raw_args: Any,
) -> ToolMessage:
    if consultation_depth >= 1:
        return ToolMessage(
            content=json.dumps(
                {
                    "ok": False,
                    "tool": "consult_peer_specialist",
                    "error": "单向因果 DAG 物理拒绝：禁止嵌套协查（consultation_depth >= 1）。",
                },
                ensure_ascii=False,
            ),
            name="consult_peer_specialist",
            tool_call_id=call_id,
        )

    allowed_targets = ALLOWED_PEER_EDGES.get(caller_role, frozenset())
    target_raw = raw_args.get("target_specialist") if isinstance(raw_args, dict) else None
    if not isinstance(target_raw, str) or target_raw not in allowed_targets:
        return ToolMessage(
            content=json.dumps(
                {
                    "ok": False,
                    "tool": "consult_peer_specialist",
                    "error": f"单向因果 DAG 物理拒绝：{caller_role} 无权逆向或越界协查 {target_raw!r}。",
                },
                ensure_ascii=False,
            ),
            name="consult_peer_specialist",
            tool_call_id=call_id,
        )

    try:
        parsed = ConsultPeerArgs.model_validate(raw_args)
    except ValidationError:
        return ToolMessage(
            content=json.dumps(
                {
                    "ok": False,
                    "tool": "consult_peer_specialist",
                    "error": "协查参数无效：target_specialist、非空 rationale 与非空 question 均为必填。",
                },
                ensure_ascii=False,
            ),
            name="consult_peer_specialist",
            tool_call_id=call_id,
        )

    if ctx.peer_consultations >= MAX_PEER_CONSULTATIONS:
        return ToolMessage(
            content=json.dumps(
                {
                    "ok": False,
                    "tool": "consult_peer_specialist",
                    "error": f"已达单轮跨智能体协查上限（{MAX_PEER_CONSULTATIONS} 次），请直接使用现有事实账本。",
                },
                ensure_ascii=False,
            ),
            name="consult_peer_specialist",
            tool_call_id=call_id,
        )

    if parsed.target_specialist in ctx.co_dispatched_roles:
        return ToolMessage(
            content=json.dumps(
                {
                    "ok": True,
                    "target_specialist": parsed.target_specialist,
                    "deduplicated": True,
                    "reply": f"{parsed.target_specialist} 已由总控在本波并行唤醒取证，无需重复协查，请直接完成本领域工具取证。",
                },
                ensure_ascii=False,
            ),
            name="consult_peer_specialist",
            tool_call_id=call_id,
        )

    ctx.peer_consultations += 1
    target = parsed.target_specialist
    peer_tag = f"{caller_role}->{target}"
    ctx.record_agent(peer_tag)

    await emit_event(
        ctx.emit,
        "agent_status",
        {
            "agent": caller_role,
            "phase": "peer_consultation",
            "target": target,
            "rationale": parsed.rationale,
            "message": parsed.question,
        },
    )

    suggested: dict[str, Any] = {}
    if parsed.line_ids:
        suggested["line_ids"] = parsed.line_ids
    if parsed.time:
        suggested["time"] = parsed.time

    before_count = len(ctx.ledger.entries)
    peer_task = SpecialistTask(
        specialist=target,
        rationale=parsed.rationale,
        goal=parsed.question,
        suggested_args=suggested,
    )
    peer_out = await run_specialist_task(
        ctx,
        peer_task,
        consultation_depth=consultation_depth + 1,
        caller_role=caller_role,
    )
    new_entries = [
        {"evidence_id": e.evidence_id, "tool": e.tool, "summary": e.summary}
        for e in ctx.ledger.entries[before_count:]
    ]
    payload = {
        "ok": True,
        "target_specialist": target,
        "agent": peer_tag,
        "line_levels": dict(ctx.ledger.line_levels),
        "new_evidence": new_entries,
        "reply": peer_out.get("final_summary", ""),
    }
    return ToolMessage(
        content=json.dumps(payload, ensure_ascii=False)[:1350],
        name="consult_peer_specialist",
        tool_call_id=call_id,
    )


async def run_specialist_task(
    ctx: TurnRuntimeContext,
    task: SpecialistTask,
    *,
    consultation_depth: int = 0,
    caller_role: str | None = None,
) -> dict[str, Any]:
    """Execute one specialist ReAct subgraph at the given causal-DAG consultation_depth."""
    role = task.specialist
    agent_tag = f"{caller_role}->{role}" if (consultation_depth >= 1 and caller_role) else role
    ctx.record_agent(agent_tag)

    if consultation_depth == 0:
        await emit_event(
            ctx.emit,
            "agent_status",
            {
                "agent": role,
                "phase": "running",
                "rationale": task.rationale,
                "message": task.goal,
            },
        )

    brief = build_specialist_brief(
        ctx,
        task,
        consultation_depth=consultation_depth,
        caller_role=caller_role,
    )
    init_state: SpecialistGraphState = {
        "ctx": ctx,
        "role": role,
        "agent_tag": agent_tag,
        "consultation_depth": consultation_depth,
        "rationale": task.rationale,
        "messages": [
            SystemMessage(content=SPECIALIST_SYSTEM_PROMPTS[role]),
            HumanMessage(content=brief),
        ],
        "step_count": 0,
        "pending_calls": [],
        "final_summary": "",
    }
    subgraph = SPECIALIST_SUBGRAPHS[role]
    return await subgraph.ainvoke(init_state, config={"recursion_limit": 20})
