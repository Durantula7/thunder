"""Master LangGraph MultiAgentEngine coordinating 4-tier memory, specialists, and 1-shot audit."""

from __future__ import annotations

import asyncio
import inspect
import re
import time
from collections.abc import Callable
from typing import Any, TypedDict
from uuid import uuid4

from langgraph.graph import END, START, StateGraph

from thunder.agent.planners import llm_settings
from thunder.application.evidence import NOTICE, ORIGIN_FIELDS
from thunder.exceptions import ThunderError

from .memory import (
    load_session_memory,
    scrub_user_message,
    update_memory_from_turn,
    validate_memory_ops,
)
from .orchestrator import OrchestratorAgent, is_decline_of_pending
from .specialists import (
    MAX_TOTAL_TOOL_CALLS,
    MAX_WAVES,
    TurnRuntimeContext,
    allow_report_compilation,
    emit_event,
    run_specialist_task,
)
from .state import (
    FactLedger,
    OrchestrationPlan,
    RecalledMemoryBundle,
    SessionMemoryV2,
    SpecialistTask,
    SuggestionChip,
)
from .synthesizer import SynthesisDraft, SynthesizerAgent, finalize_suggestions
from .tools_v2 import V2_TOOL_LABELS, bind_report_progress, execute_v2_tool
from .verifier import audit_answer, render_ledger_fallback

_MITIGATION_INTENT_RE = re.compile(r"措施|处置|对策|应对|防雷建议|整改|方案|规程")


def create_default_chat_model() -> Any:
    """Instantiate the real DeepSeek/OpenAI-compatible model from environment settings."""
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        **llm_settings(),
        temperature=0,
        max_retries=0,
        timeout=45,
    )


def _append_notice(markdown: str) -> str:
    body = (markdown or "").strip()
    if not body:
        return NOTICE
    if NOTICE in body:
        return body
    return f"{body}\n\n{NOTICE}"


def _derive_selection(status: str, ledger: FactLedger, plan: OrchestrationPlan) -> dict[str, Any] | None:
    if status != "answered":
        return None
    if isinstance(ledger.draft_report, dict):
        if all(ledger.draft_report.get(k) is not None for k in ORIGIN_FIELDS):
            return {k: ledger.draft_report[k] for k in ORIGIN_FIELDS} | {"line_id": None}

    forecast_tools = {
        "assess_lines_risk",
        "rank_all_lines",
        "query_grid_forecast",
        "diagnose_forecast_verification",
    }
    for entry in reversed(ledger.entries):
        if entry.tool not in forecast_tools:
            continue
        data = entry.data
        if not all(data.get(k) is not None for k in ORIGIN_FIELDS):
            continue
        line_id: str | None = None
        if entry.tool == "assess_lines_risk":
            q_lines = entry.query.get("line_ids") or []
            if len(q_lines) == 1:
                line_id = q_lines[0]
        elif isinstance(entry.query.get("line_id"), str):
            line_id = entry.query["line_id"]
        elif len(plan.line_ids) == 1:
            line_id = plan.line_ids[0]
        return {k: data[k] for k in ORIGIN_FIELDS} | {"line_id": line_id}
    return None


def _unpublish_draft_if_failed(ledger: FactLedger) -> None:
    """Ensure uncommitted report drafts never leak report_id if turn status != 'answered'."""
    if ledger.draft_report is None:
        return
    ledger.draft_report = None
    ledger.public_evidence = [
        ev for ev in ledger.public_evidence if ev.get("tool") != "compile_warning_report"
    ]
    for step in ledger.trace_steps:
        if step.get("tool") == "compile_warning_report":
            step["summary"] = "报告草稿未提交。"
    for call in ledger.raw_calls:
        if call.get("tool") == "compile_warning_report":
            call["result"] = {"ok": True, "tool": "compile_warning_report", "summary": "报告草稿未提交。"}


class SupervisorGraphState(TypedDict, total=False):
    ctx: TurnRuntimeContext
    raw_state: dict[str, Any]
    ui_context: dict[str, Any] | None
    board_hint: dict[str, Any] | None
    recalled: RecalledMemoryBundle
    memories_used: list[str]
    session_memory: SessionMemoryV2
    plan: OrchestrationPlan
    active_wave_tasks: list[SpecialistTask]
    deferred_wave_tasks: list[SpecialistTask]
    status: str
    early_answer: str
    synth_draft: SynthesisDraft
    synth_messages: list[Any]
    verified_markdown: str
    final_suggestions: list[SuggestionChip]
    safe_memory_ops: list[dict[str, Any]]
    response: dict[str, Any]


class MultiAgentEngine:
    """Causal-DAG LangGraph Multi-Agent engine with 4-tier memory & deterministic audit loop."""

    mode = "llm"

    def __init__(self, model: Any = None, *, max_iterations: int = 6) -> None:
        self.model = model if model is not None else create_default_chat_model()
        self.max_iterations = max(1, min(8, int(max_iterations)))
        self.orchestrator = OrchestratorAgent(self.model)
        self.synthesizer = SynthesizerAgent(self.model)
        self.graph = self._compile()

    def _compile(self):
        graph = StateGraph(SupervisorGraphState)
        graph.add_node("load_memory", self._load_memory)
        graph.add_node("orchestrate", self._orchestrate)
        graph.add_node("capability_check", self._capability_check)
        graph.add_node("dispatch_wave", self._dispatch_wave)
        graph.add_node("evaluate_completeness", self._evaluate_completeness)
        graph.add_node("synthesize", self._synthesize)
        graph.add_node("audit", self._audit)
        graph.add_node("finalize", self._finalize)

        graph.add_edge(START, "load_memory")
        graph.add_edge("load_memory", "orchestrate")
        graph.add_conditional_edges("orchestrate", self._route_after_orchestrate)
        graph.add_conditional_edges(
            "capability_check",
            lambda s: "finalize" if s.get("early_answer") else "synthesize",
        )
        graph.add_edge("dispatch_wave", "evaluate_completeness")
        graph.add_conditional_edges("evaluate_completeness", self._route_after_completeness)
        graph.add_conditional_edges(
            "synthesize",
            lambda s: "finalize" if s.get("early_answer") else "audit",
        )
        graph.add_edge("audit", "finalize")
        graph.add_edge("finalize", END)
        return graph.compile(name="lightning_multi_supervisor")

    async def _load_memory(self, state: SupervisorGraphState) -> dict[str, Any]:
        ctx = state["ctx"]
        session_mem = load_session_memory(state.get("raw_state"), ctx.q.version)
        recalled_bundle = state["recalled"]
        memories_used = [
            str(m["memory_id"])
            for m in recalled_bundle.long_term
            if isinstance(m, dict) and m.get("memory_id")
        ]
        ctx.record_agent("orchestrator")
        await emit_event(
            ctx.emit,
            "agent_status",
            {
                "agent": "orchestrator",
                "phase": "orchestrating",
                "message": "正在装载四层持久化记忆并解析时空指代与任务边界…",
            },
        )
        return {
            "session_memory": session_mem,
            "memories_used": memories_used,
        }

    async def _orchestrate(self, state: SupervisorGraphState) -> dict[str, Any]:
        ctx = state["ctx"]
        session_mem = state["session_memory"]
        clean_msg = scrub_user_message(ctx.user_message).strip()

        # Fast deterministic cancellation when user declines an active window negotiation ("不用")
        if is_decline_of_pending(clean_msg, session_mem):
            cancel_plan = OrchestrationPlan(route="meta_chat", intent_label="cancel_negotiation")
            ctx.plan = cancel_plan
            return {
                "plan": cancel_plan,
                "status": "answered",
                "early_answer": "已取消本次替代预测窗口查询，未调用预测工具。如需改查未来 1 小时（near/0）或 3 小时（near/1），请随时告知。",
                "final_suggestions": [],
                "safe_memory_ops": [],
            }

        try:
            plan = await self.orchestrator.plan(
                user_message=ctx.user_message,
                version=ctx.q.version,
                memory=session_mem,
                recalled=state["recalled"],
                ui_context=state.get("ui_context"),
                board_hint=state.get("board_hint"),
                invoke_llm=ctx.invoke_llm,
            )
        except TimeoutError:
            return self._abort_error("大模型编排或请求超时，未完成研判，请稍后重试。")
        except ThunderError as exc:
            return self._abort_error(exc.message)
        except Exception:  # noqa: BLE001 - never leak SDK tracebacks or silently fall back to RulePlanner
            return self._abort_error("大模型编排服务暂不可用，未生成研判结论，请核对模型配置或稍后重试。")

        ctx.plan = plan
        active_tasks: list[SpecialistTask] = []
        deferred_tasks: list[SpecialistTask] = []

        if plan.route == "dispatch":
            has_risk = any(t.specialist == "forecast_risk" for t in plan.tasks)
            has_action = any(t.specialist == "action_report" for t in plan.tasks)
            if has_risk and has_action and not ctx.ledger.line_levels and not allow_report_compilation(clean_msg):
                # Stage dependent action_report for Wave 2 so it consumes Wave-1 verified risk levels!
                active_tasks = [t for t in plan.tasks if t.specialist != "action_report"]
                deferred_tasks = [t for t in plan.tasks if t.specialist == "action_report"]
            else:
                active_tasks = list(plan.tasks)

            rationale_str = "；".join(f"{t.specialist}: {t.rationale}" for t in active_tasks)[:300]
            await emit_event(
                ctx.emit,
                "agent_status",
                {
                    "agent": "orchestrator",
                    "phase": "dispatch",
                    "rationale": rationale_str,
                    "message": f"已按最小集编排 {len(active_tasks)} 个专业子智能体执行第 1 波研判。",
                },
            )
        else:
            rationale_str = f"路由决策：{plan.route}（{plan.intent_label}）"

        recalled_bundle = state["recalled"]
        await emit_event(
            ctx.emit,
            "thread_node",
            {
                "node_type": "memory_plan",
                "agent": "orchestrator",
                "title": "记忆召回与总控编排",
                "route": plan.route,
                "intent_label": plan.intent_label,
                "time_anchor": plan.time_anchor,
                "product": plan.product,
                "head": plan.head,
                "line_ids": list(plan.line_ids),
                "memories_count": len(recalled_bundle.long_term) + len(recalled_bundle.episodes),
                "episodes_count": len(recalled_bundle.episodes),
                "memories": [
                    {
                        "memory_id": str(m.get("memory_id", "")),
                        "kind": str(m.get("kind", "")),
                        "content": str(m.get("content", ""))[:120],
                    }
                    for m in recalled_bundle.long_term[:6]
                    if isinstance(m, dict)
                ],
                "specialists": [t.specialist for t in active_tasks],
                "rationale": rationale_str,
                "summary": (
                    f"命中 {len(recalled_bundle.long_term)} 条长期记忆、{len(recalled_bundle.episodes)} 条情景摘要；"
                    f"派发 {len(active_tasks)} 个专家子智能体"
                    if plan.route == "dispatch"
                    else f"总控路由：{plan.route}（{plan.intent_label}）"
                ),
            },
        )

        status_map = {
            "clarify": "need_input",
            "negotiate_window": "need_input",
            "pure_refuse": "refused",
            "meta_chat": "answered",
            "dispatch": "answered",
        }
        return {
            "plan": plan,
            "status": status_map.get(plan.route, "answered"),
            "active_wave_tasks": active_tasks,
            "deferred_wave_tasks": deferred_tasks,
        }

    @staticmethod
    def _route_after_orchestrate(state: SupervisorGraphState) -> str:
        if state.get("early_answer"):
            return "finalize"
        plan = state["plan"]
        if plan.route in ("pure_refuse", "meta_chat"):
            return "capability_check"
        if plan.route in ("clarify", "negotiate_window"):
            return "synthesize"
        return "dispatch_wave"

    async def _capability_check(self, state: SupervisorGraphState) -> dict[str, Any]:
        ctx = state["ctx"]
        plan = state["plan"]
        rationale = (
            "核实系统 2 km 网格物理能力边界与支持产品范围"
            if plan.route == "pure_refuse"
            else "读取当前激活数据版本、运行模式与可用预测产品目录"
        )
        try:
            timeout_s = ctx.remaining(5.0)
            out = await asyncio.wait_for(
                asyncio.to_thread(
                    execute_v2_tool,
                    ctx.q,
                    ctx.ledger,
                    agent_name="orchestrator",
                    iteration=1,
                    tool_name="inspect_system_capabilities",
                    args={},
                    trace_id=ctx.trace_id,
                    call_id=uuid4().hex,
                    rationale=rationale,
                ),
                timeout=timeout_s,
            )
            ctx.tool_calls += 1
            res = out["result"]
            await emit_event(
                ctx.emit,
                "tool_step",
                {
                    "iteration": 1,
                    "agent": "orchestrator",
                    "tool": "inspect_system_capabilities",
                    "query_summary": f"当前发布与查询能力 | 理由：{rationale}",
                    "ok": bool(res.get("ok")),
                    "summary": res.get("summary", res.get("error", "")),
                    "elapsed_ms": float(out.get("elapsed_ms", 0.0)),
                    "sources": list(res.get("sources") or []),
                    "error": res.get("error"),
                    "deduplicated": bool(out.get("deduplicated")),
                },
            )
        except TimeoutError:
            return self._abort_error("系统能力核验超时，请稍后重试。")
        except Exception:  # noqa: BLE001
            return self._abort_error("系统能力核验失败，请检查数据目录。")
        return {}

    async def _dispatch_wave(self, state: SupervisorGraphState) -> dict[str, Any]:
        ctx = state["ctx"]
        tasks = state.get("active_wave_tasks") or []
        if not tasks:
            return {}
        ctx.co_dispatched_roles = {t.specialist for t in tasks}
        try:
            if len(tasks) == 1:
                await run_specialist_task(ctx, tasks[0], consultation_depth=0)
            else:
                await asyncio.gather(
                    *(run_specialist_task(ctx, task, consultation_depth=0) for task in tasks)
                )
        except TimeoutError:
            return self._abort_error("专家子智能体研判超时，未生成完整结论，请稍后重试。")
        except ThunderError as exc:
            return self._abort_error(exc.message)
        except Exception:  # noqa: BLE001 - never silently fall back to RulePlanner
            return self._abort_error("专家子智能体推理异常，未生成结论，请核对模型服务状态。")
        finally:
            ctx.co_dispatched_roles = set()
        return {"active_wave_tasks": []}

    async def _evaluate_completeness(self, state: SupervisorGraphState) -> dict[str, Any]:
        if state.get("early_answer"):
            return {}
        ctx = state["ctx"]
        plan = state["plan"]
        deferred = list(state.get("deferred_wave_tasks") or [])

        # Check if Wave-2 follow-up is required (max 2 waves)
        if ctx.wave < MAX_WAVES:
            if deferred:
                if ctx.tool_calls >= ctx.max_tool_calls:
                    ctx.max_tool_calls = ctx.tool_calls + 2
                ctx.wave += 1
                await emit_event(
                    ctx.emit,
                    "agent_status",
                    {
                        "agent": "orchestrator",
                        "phase": "dispatch",
                        "rationale": deferred[0].rationale,
                        "message": "第 1 波风险定级已完成，启动第 2 波下游运维处置专家匹配方案。",
                    },
                )
                return {"active_wave_tasks": deferred, "deferred_wave_tasks": []}

            action_ran = any(
                ag == "action_report" or ag.endswith("->action_report") for ag in ctx.agents_invoked
            )
            has_measures_or_report = any(
                e.tool in ("lookup_measures_and_regulations", "compile_warning_report")
                for e in ctx.ledger.entries
            )
            wants_report = allow_report_compilation(ctx.user_message)
            wants_mitigation = bool(
                _MITIGATION_INTENT_RE.search(ctx.user_message)
                or any(k in (plan.intent_label or "").lower() for k in ("mitigation", "measure", "action"))
            )
            if (
                not action_ran
                and not has_measures_or_report
                and ctx.ledger.entries
                and (wants_mitigation or wants_report)
                and (ctx.tool_calls < ctx.max_tool_calls or wants_report)
            ):
                if ctx.tool_calls >= ctx.max_tool_calls:
                    ctx.max_tool_calls = ctx.tool_calls + 1
                ctx.wave += 1
                lvl_desc = (
                    "、".join(f"{k}={v}" for k, v in sorted(ctx.ledger.line_levels.items()))
                    or "第1波核定态势"
                )
                w2_goal = (
                    "编制指定起报时刻的正式五段式雷电风险预警报告"
                    if wants_report
                    else f"结合第 1 波已核定风险等级（{lvl_desc}），检索匹配的 10 kV 防雷处置措施与规程索引"
                )
                w2_task = SpecialistTask(
                    specialist="action_report",
                    rationale=f"第 1 波已完成风险评估（{lvl_desc}），第 2 波按实测等级匹配下游防雷处置对策与规程出处",
                    goal=w2_goal,
                )
                await emit_event(
                    ctx.emit,
                    "agent_status",
                    {
                        "agent": "orchestrator",
                        "phase": "dispatch",
                        "rationale": w2_task.rationale,
                        "message": "第 1 波证据已就绪，启动第 2 波运维处置专家联动。",
                    },
                )
                return {"active_wave_tasks": [w2_task], "deferred_wave_tasks": []}

        # If all dispatched tool calls failed and produced zero grounded FactLedger entries, fail cleanly
        if plan.route == "dispatch" and not ctx.ledger.entries:
            if ctx.tool_errors:
                err_join = "；".join(dict.fromkeys(ctx.tool_errors))
                return self._abort_error(f"未能取得有效研判证据：{err_join}")
            if ctx.tool_calls >= ctx.max_tool_calls:
                return {
                    "status": "max_iterations",
                    "early_answer": "已达到单轮最大工具调用预算，未能取得完整研判证据，请缩小查询范围后重试。",
                    "final_suggestions": [],
                    "safe_memory_ops": [],
                }

        return {}

    @staticmethod
    def _route_after_completeness(state: SupervisorGraphState) -> str:
        if state.get("early_answer"):
            return "finalize"
        if state.get("active_wave_tasks"):
            return "dispatch_wave"
        return "synthesize"

    async def _synthesize(self, state: SupervisorGraphState) -> dict[str, Any]:
        ctx = state["ctx"]
        ctx.record_agent("synthesizer")
        await emit_event(
            ctx.emit,
            "agent_status",
            {
                "agent": "synthesizer",
                "phase": "synthesizing",
                "message": "正在汇总共享事实账本与持久记忆生成研判结论…",
            },
        )
        try:
            draft, synth_msgs = await self.synthesizer.synthesize(
                user_message=ctx.user_message,
                version=ctx.q.version,
                plan=state["plan"],
                ledger=ctx.ledger,
                memory=state["session_memory"],
                recalled=state["recalled"],
                invoke_llm=ctx.invoke_llm,
            )
            return {
                "synth_draft": draft,
                "synth_messages": synth_msgs,
            }
        except TimeoutError:
            return self._abort_error("结论合成超时，未生成研判答复，请稍后重试。")
        except ThunderError as exc:
            return self._abort_error(exc.message)
        except Exception:  # noqa: BLE001
            return self._abort_error("结论合成服务暂不可用，请检查大模型配置或稍后重试。")

    async def _audit(self, state: SupervisorGraphState) -> dict[str, Any]:
        ctx = state["ctx"]
        plan = state["plan"]
        draft = state["synth_draft"]

        answer_md = draft.answer
        memory_ops = draft.memory_ops
        draft_chips = draft.suggestions
        from_json = draft.from_json

        if not answer_md:
            if plan.route == "clarify" and plan.clarify_question:
                answer_md = plan.clarify_question
            elif plan.route == "negotiate_window" and plan.window_proposal:
                answer_md = plan.window_proposal
            else:
                answer_md = render_ledger_fallback(ctx.ledger, plan)

        audit1 = audit_answer(answer_md, ctx.ledger, plan)
        repaired_used = False
        fallback_used = False
        if not audit1.ok:
            await emit_event(
                ctx.emit,
                "agent_status",
                {
                    "agent": "verifier",
                    "phase": "auditing",
                    "message": "事实账本门禁检出偏差，正在触发 1 次自愈重修…",
                },
            )
            repaired_ok = False
            try:
                repaired = await self.synthesizer.repair(
                    prior_messages=state["synth_messages"],
                    repair_prompt=audit1.repair_prompt,
                    invoke_llm=ctx.invoke_llm,
                )
                if repaired.answer:
                    audit2 = audit_answer(repaired.answer, ctx.ledger, plan)
                    if audit2.ok:
                        answer_md = repaired.answer
                        if repaired.memory_ops:
                            memory_ops = repaired.memory_ops
                        if repaired.suggestions:
                            draft_chips = repaired.suggestions
                            from_json = repaired.from_json
                        repaired_ok = True
                        repaired_used = True
                    else:
                        violations_note = "；".join(audit2.violations)[:300]
                else:
                    violations_note = "重修输出为空"
            except Exception:  # noqa: BLE001 - if repair times out or errors, fall back to deterministic ledger summary!
                violations_note = "；".join(audit1.violations)[:300]

            if not repaired_ok:
                fallback_used = True
                answer_md = render_ledger_fallback(ctx.ledger, plan)
                if ctx.ledger.raw_calls:
                    ctx.ledger.raw_calls[-1]["render_fallback"] = (
                        f"模型合成未通过事实账本核验（{violations_note}），已回退至已核验事实摘要。"
                    )

        await emit_event(
            ctx.emit,
            "thread_node",
            {
                "node_type": "audit_pass",
                "agent": "verifier",
                "title": "事实账本零幻觉核验通过",
                "verified": True,
                "repaired": repaired_used,
                "fallback": fallback_used,
                "evidence_count": len(ctx.ledger.public_evidence),
                "report_ready": ctx.ledger.draft_report is not None,
                "summary": (
                    f"已完成 {len(ctx.ledger.public_evidence)} 项证据零幻觉核验"
                    + ("（经 1 次自愈重修通过）" if repaired_used else "")
                    + ("（已回退确定性事实账本摘要）" if fallback_used else "")
                ),
            },
        )

        safe_ops = validate_memory_ops(memory_ops)
        final_chips = finalize_suggestions(
            draft_chips,
            from_json=from_json,
            plan=plan,
            ledger=ctx.ledger,
            raw_user_message=ctx.user_message,
            board_hint=state.get("board_hint"),
        )
        return {
            "verified_markdown": answer_md,
            "safe_memory_ops": safe_ops,
            "final_suggestions": final_chips,
        }

    async def _finalize(self, state: SupervisorGraphState) -> dict[str, Any]:
        ctx = state["ctx"]
        status = state.get("status", "answered")
        plan = state.get("plan") or OrchestrationPlan(route="meta_chat", intent_label=status)
        body_md = state.get("early_answer") or state.get("verified_markdown") or ""

        if status != "answered":
            _unpublish_draft_if_failed(ctx.ledger)

        full_answer = _append_notice(body_md)

        # Post-audit streaming ONLY: never emit answer_chunk until audit/fallback has completed!
        await emit_event(ctx.emit, "answer_chunk", {"delta": full_answer})

        safe_ops = state.get("safe_memory_ops") or []
        suggestions = state.get("final_suggestions") or []
        session_mem = state.get("session_memory") or load_session_memory(
            state.get("raw_state"), ctx.q.version
        )

        mem_pkg = update_memory_from_turn(
            session_mem,
            version=ctx.q.version,
            user_message=ctx.user_message,
            plan=plan if status != "tool_error" else None,
            ledger=ctx.ledger if status == "answered" else None,
            answer_text=body_md,
            status=status,
            raw_memory_ops=safe_ops if status != "tool_error" else [],
        )

        selection = _derive_selection(status, ctx.ledger, plan)
        draft = ctx.ledger.draft_report if status == "answered" else None
        report_id = draft.get("report_id") if isinstance(draft, dict) else None
        iterations = ctx.wave if (plan.route == "dispatch" and ctx.ledger.trace_steps) else len(ctx.ledger.trace_steps)

        chat_payload: dict[str, Any] = {
            "version": ctx.q.version,
            "request_id": ctx.trace_id,
            "trace_id": ctx.trace_id,
            "planner": "llm",
            "status": status,
            "iterations": iterations,
            "answer": full_answer,
            "selection": selection,
            "report_id": report_id,
            "plan": [V2_TOOL_LABELS.get(s["tool"], s["tool"]) for s in ctx.ledger.trace_steps],
            "steps": [s["summary"] for s in ctx.ledger.trace_steps],
            "sources": list(
                dict.fromkeys(src for s in ctx.ledger.trace_steps for src in s.get("sources", []))
            ),
            "suggestions": [chip.model_dump() for chip in suggestions],
            "agents_invoked": list(ctx.agents_invoked),
            "memories_used": list(state.get("memories_used") or []),
        }

        return {
            "response": {
                "chat": chat_payload,
                "steps": ctx.ledger.trace_steps,
                "evidence": ctx.ledger.public_evidence,
                "calls": ctx.ledger.raw_calls,
                "draft": draft,
                "state": mem_pkg["state"],
                "episodes": mem_pkg["episodes"],
                "memory_ops": mem_pkg["memory_ops"],
                "model_calls": ctx.model_calls,
            }
        }

    @staticmethod
    def _abort_error(message: str) -> dict[str, Any]:
        return {
            "status": "tool_error",
            "early_answer": message,
            "final_suggestions": [],
            "safe_memory_ops": [],
        }

    async def chat(
        self,
        q: Any,
        message: str,
        context: dict[str, Any] | None,
        state: dict[str, Any] | None,
        trace_id: str,
        deadline: float,
        *,
        recalled_memories: dict[str, Any] | RecalledMemoryBundle | None = None,
        board_hint: dict[str, Any] | None = None,
        emit: Callable[[dict[str, Any]], Any] | None = None,
        max_iterations: int = 6,
    ) -> dict[str, Any]:
        work_until = deadline - 3.0
        ledger = FactLedger(version=q.version)
        tool_budget = min(MAX_TOTAL_TOOL_CALLS, max(2, int(max_iterations) + 2))

        recalled_bundle = (
            recalled_memories.model_copy(deep=True)
            if isinstance(recalled_memories, RecalledMemoryBundle)
            else RecalledMemoryBundle.model_validate(recalled_memories or {})
        )
        loop = asyncio.get_running_loop()
        seen_sources: list[str] = []

        async def _deliver(item: dict[str, Any]) -> None:
            if emit is None:
                return
            res = emit(item)
            if inspect.isawaitable(res):
                await res

        async def wrapped_emit(item: dict[str, Any]) -> None:
            if emit is None or not isinstance(item, dict):
                return
            await _deliver(item)
            ev = item.get("event")
            data = item.get("data")
            if not isinstance(data, dict):
                return
            if ev == "agent_status" and data.get("phase") == "peer_consultation":
                caller = str(data.get("agent", ""))
                target = str(data.get("target", ""))
                await _deliver(
                    {
                        "event": "thread_node",
                        "data": {
                            "node_type": "peer_fork",
                            "agent": f"{caller}->{target}",
                            "caller": caller,
                            "target": target,
                            "title": f"单向协查：{caller} → {target}",
                            "rationale": str(data.get("rationale", "")),
                            "question": str(data.get("message", "")),
                            "summary": str(data.get("message", "")),
                        },
                    }
                )
            elif ev == "tool_step":
                step_sources = [str(s) for s in (data.get("sources") or []) if s]
                new_sources = [s for s in step_sources if s not in seen_sources]
                if data.get("ok") and new_sources:
                    seen_sources.extend(new_sources)
                    await _deliver(
                        {
                            "event": "thread_node",
                            "data": {
                                "node_type": "dataset_using",
                                "agent": str(data.get("agent", "orchestrator")),
                                "tool": str(data.get("tool", "")),
                                "title": f"Using {', '.join(new_sources)}",
                                "sources": new_sources,
                                "all_sources": list(seen_sources),
                                "summary": f"挂载数据源：{', '.join(new_sources)}",
                            },
                        }
                    )
                tool_key = str(data.get("tool", ""))
                await _deliver(
                    {
                        "event": "thread_node",
                        "data": {
                            "node_type": "specialist_step",
                            "iteration": int(data.get("iteration", 1)),
                            "agent": str(data.get("agent", "orchestrator")),
                            "tool": tool_key,
                            "tool_label": V2_TOOL_LABELS.get(tool_key, tool_key),
                            "query_summary": str(data.get("query_summary", "")),
                            "ok": bool(data.get("ok", True)),
                            "summary": str(data.get("summary", "")),
                            "elapsed_ms": float(data.get("elapsed_ms", 0.0)),
                            "sources": step_sources,
                            "deduplicated": bool(data.get("deduplicated", False)),
                            "is_peer": "->" in str(data.get("agent", "")),
                        },
                    }
                )

        def report_progress_cb(chunk: dict[str, Any]) -> None:
            if emit is None or not isinstance(chunk, dict):
                return
            events_to_push: list[dict[str, Any]] = []
            if isinstance(chunk.get("meta"), dict):
                events_to_push.append({"event": "report_meta", "data": chunk["meta"]})
            chunk_payload: dict[str, Any] = {
                "section": chunk.get("section", ""),
                "index": int(chunk.get("index", 1)),
                "total": int(chunk.get("total", 5)),
                "delta": chunk.get("delta", ""),
            }
            if isinstance(chunk.get("meta"), dict):
                chunk_payload["meta"] = chunk["meta"]
            events_to_push.append({"event": "report_chunk", "data": chunk_payload})
            for evt in events_to_push:
                if inspect.iscoroutinefunction(emit):
                    asyncio.run_coroutine_threadsafe(emit(evt), loop)
                else:
                    res = emit(evt)
                    if inspect.isawaitable(res):
                        asyncio.run_coroutine_threadsafe(res, loop)

        ctx = TurnRuntimeContext(
            q=q,
            model=self.model,
            ledger=ledger,
            plan=OrchestrationPlan(),
            user_message=message,
            trace_id=trace_id,
            until=work_until,
            emit=wrapped_emit if emit is not None else None,
            max_tool_calls=tool_budget,
        )

        if work_until - time.monotonic() <= 0:
            init_abort: SupervisorGraphState = {
                "ctx": ctx,
                "raw_state": state if isinstance(state, dict) else {},
                "recalled": recalled_bundle,
                "memories_used": [],
                **self._abort_error("大模型请求超时，未完成研判，请稍后重试。"),
            }
            done = await self._finalize(init_abort)
            return done["response"]

        with bind_report_progress(report_progress_cb if emit is not None else None):
            out = await self.graph.ainvoke(
                {
                    "ctx": ctx,
                    "raw_state": state if isinstance(state, dict) else {},
                    "ui_context": context,
                    "board_hint": board_hint,
                    "recalled": recalled_bundle,
                },
                config={"recursion_limit": 30},
            )
        return out["response"]
