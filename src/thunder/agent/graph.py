"""A bounded supervisor and three single-step tool subgraphs, compiled once per agent."""

from __future__ import annotations

import asyncio
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Annotated, TypedDict
from uuid import uuid4

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from thunder.application.evidence import (
    LABELS,
    NOTICE,
    ORIGIN_FIELDS,
    conditions,
    public_record,
    render,
    require,
)
from thunder.exceptions import DataNotReadyError, ThunderError, ToolInputError
from thunder.grid_utils import forecast_window

from .context import resolve
from .planners import LLMPlanner, RulePlanner, scripted
from .policy import Step, authorize, steps
from .state import Queries, Resolution
from .tools import TOOLS, Execution, execute, normalize

_MAX_ROUNDS = 6
_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="m6-query")
_REFUSAL = (
    "系统不能判断带电作业安全、巡检排班、单塔雷击或跳闸概率，也不在问答中给出整段逐小时预报。"
    "可以改问“指定起报时刻，哪些线路的走廊风险较高？”"
)
_MISSING = "请说明要查询实况、格点概率、线路风险、排行、措施还是生成报告，并提供相关时间或线路。"


@dataclass(frozen=True)
class Request:
    q: Queries
    trace_id: str
    until: float
    message: str = ""
    ui: dict | None = None
    previous: dict | None = None
    limit: int = _MAX_ROUNDS

    def remaining(self, maximum: float) -> float:
        left = self.until - time.monotonic()
        if left <= 0:
            raise TimeoutError
        return min(left, maximum)


class Batch(TypedDict):
    req: Request
    iteration: int
    batch: list[dict]
    results: list[dict]


class Run(TypedDict, total=False):
    req: Request
    resolution: Resolution
    messages: Annotated[list[BaseMessage], add_messages]
    iteration: int
    model_calls: int
    status: str
    note: str
    step: Step | None
    batch: list[dict]
    results: list[dict]
    calls: list[dict]
    style: str
    response: dict


async def _execute(req: Request, role: str, iteration: int, command: dict) -> dict:
    name, params, cid = command["name"], command["args"], command["id"]
    start = time.monotonic()
    error = None
    try:
        limit = req.remaining(6 if name == "build_report" else 3)
        # Worker results are pure data. A timed out query can never publish or update the conversation.
        job = asyncio.get_running_loop().run_in_executor(
            _POOL, execute, req.q, name, params, req.trace_id, cid
        )
        item = await asyncio.wait_for(job, timeout=limit)
    except TimeoutError:
        error = DataNotReadyError(f"{LABELS[name]}查询超时，未取得完整证据。")
    except ThunderError as exc:
        error = exc
    except Exception:  # noqa: BLE001 - no raw provider exceptions in tool evidence
        error = DataNotReadyError(f"{LABELS[name]}查询异常，请检查对应数据。")
    if error:
        item = Execution({"ok": False, "tool": name, "error": error.message})
    return {
        "call_id": cid,
        "iteration": iteration,
        "agent": role,
        "tool": name,
        "query": params,
        "result": item.result,
        "facts": item.facts,
        "draft": item.draft,
        "elapsed_ms": round((time.monotonic() - start) * 1000, 3),
    }


def _compile_group(role: str):
    whitelist = frozenset(name for name, spec in TOOLS.items() if spec.role == role)

    async def invoke(state: Batch):
        batch = state["batch"]
        if not batch or any(cmd["name"] not in whitelist for cmd in batch):
            raise ToolInputError("子图没有本次工具执行权限。")
        results = await asyncio.gather(
            *(_execute(state["req"], role, state["iteration"], cmd) for cmd in batch)
        )
        return {"results": results}

    graph = StateGraph(Batch)
    graph.add_node(role + "_tools", invoke)
    graph.add_edge(START, role + "_tools")
    graph.add_edge(role + "_tools", END)
    return graph.compile(name=role)


def _project(calls: list[dict], req: Request, publish: bool) -> dict:
    """Separate the private audit payload from summaries allowed on the public API."""
    public, evidence, records, draft = [], [], [], None
    for c in calls:
        row = {k: v for k, v in c.items() if k != "draft"}
        if c.get("denied"):
            records.append(row)
            continue
        result = c["result"]
        summary = result.get("summary", result.get("error", ""))
        public.append(
            {
                "iteration": c["iteration"],
                "agent": c["agent"],
                "tool": c["tool"],
                "query_summary": conditions(c["query"]),
                "ok": result["ok"],
                "summary": summary,
                "elapsed_ms": c["elapsed_ms"],
                "sources": result.get("sources", []),
                "error": result.get("error"),
            }
        )
        if c.get("draft"):
            if publish:
                draft = c["draft"]
                evidence.extend(draft["evidence"])
            else:
                public[-1]["summary"] = "报告草稿未提交。"
                row["result"] = {
                    "tool": c["tool"],
                    "ok": True,
                    "summary": "报告草稿未提交。",
                }
                row.pop("facts", None)
        elif result["ok"]:
            entry = public_record(
                c["evidence_id"],
                c["call_id"],
                req.trace_id,
                req.q.version,
                c["tool"],
                c["query"],
                result["sources"],
                summary,
                result["data"].get("model_version"),
            )
            if c["tool"] == "search_measures":
                entry.update(c["facts"])
            evidence.append(entry)
        records.append(row)
    return {"steps": public, "evidence": evidence, "calls": records, "draft": draft}


def _verify(run: Run) -> tuple[str, dict | None]:
    """The planner supplies references and style only. Numeric claims come from bound fields."""
    r, calls = run["resolution"], run["calls"]
    t, req = r.task, run["req"]
    if r.status:
        return r.note, None
    if t.intent == "refuse":
        failed = not calls or any(not c["result"]["ok"] for c in calls)
        return _REFUSAL + (" 能力查询暂不可用。" if failed else ""), None
    valid = [c for c in calls if not c.get("denied") and c["result"]["ok"]]
    expected = steps(t, valid)
    if run["status"] == "answered":
        require(
            bool(expected) and sum(len(s.queries) for s in expected) == len(valid),
            "必需证据不完整，不能给出完整结论。",
        )
    parts, selection = [], None
    model = None
    for call in valid:
        name, p = call["tool"], call["query"]
        require(
            any(
                step.name == name and any(normalize(name, q) == p for q in step.queries)
                for step in expected
            ),
            "证据与查询范围不匹配。",
        )
        result = call["result"]
        require(
            result["query"] == p and result["tool"] == name, "证据与调用编号不匹配。"
        )
        data = result["data"]
        if name == "build_report":
            if run["status"] == "answered":
                draft = call["draft"]
                require(
                    draft["version"] == req.q.version and len(draft["evidence"]) == 5,
                    "报告证据不完整。",
                )
                selection = {k: draft[k] for k in ORIGIN_FIELDS} | {"line_id": None}
                parts.append(
                    f"已生成全域风险预警报告，列出前 {p['top_n']} 条重点线路，附五段正文与证据。"
                )
            continue
        if name == "get_data_capabilities" and t.intent == "report":
            continue
        if name in ("assess_line_risk", "rank_risk_lines", "query_grid_probability"):
            if model:
                require(data["model_version"] == model, "组合证据来自不同的模型版本。")
            model = data["model_version"]
            selection = {k: data[k] for k in ORIGIN_FIELDS} | {"line_id": t.line_id}
        value = render(
            name,
            data,
            p,
            focus=t.line_id,
            explain=t.explanation or run.get("style") == "explain",
        )
        if name == "search_measures" and p.get("risk_level"):
            value += "\n等级推荐来自项目规则，不能视为规程直接规定。"
        parts.append(f"[{call['evidence_id']}] {value}")

    if selection:
        w = forecast_window(**t.forecast)
        prefix = "未指定预测时长，默认未来 3 小时。" if t.default_window else ""
        prefix += (
            f"请求 {w['requested_time']}，实际起报 {w['frame_time']}，{w['product']}/{w['head']}，"
            f"预测有效窗 [{w['valid_start']}, {w['valid_end']})。"
        )
        parts.insert(0, prefix)
    if run.get("note"):
        parts.append(run["note"])
    if run["status"] != "answered":
        selection = None
    return "\n".join(parts) or _MISSING, selection


def _refs(run: Run) -> list[str]:
    return [
        x["evidence_id"]
        for x in run["calls"]
        if not x.get("denied") and x["result"]["ok"]
    ]


def _stop(note: str, status="tool_error") -> dict:
    return {"status": status, "note": note}


class LightningAgent:
    def __init__(self, planner="rule", *, max_iterations: int = 6):
        self.limit = min(_MAX_ROUNDS, max(1, max_iterations))
        self.multi_engine = None
        if isinstance(planner, str):
            if planner not in {"rule", "llm"}:
                raise ValueError("PLANNER 仅支持 rule 或 llm。")
            if planner == "llm":
                from .multi.supervisor_graph import MultiAgentEngine

                self.multi_engine = MultiAgentEngine(max_iterations=self.limit)
                self.planner = self.multi_engine
            else:
                self.planner = RulePlanner()
        else:
            from .multi.supervisor_graph import MultiAgentEngine

            if isinstance(planner, MultiAgentEngine):
                self.multi_engine = planner
            self.planner = planner
        self._model_slots = asyncio.Semaphore(2)
        self.groups = {r: _compile_group(r) for r in ("obs", "risk", "report")}
        self.graph = (
            self.multi_engine.graph
            if self.multi_engine is not None
            else self._compile()
        )

    def _compile(self):
        graph = StateGraph(Run)
        for node in (
            "resolve",
            "decide",
            "validate",
            "dispatch",
            "observe",
            "verify",
            "finalize",
        ):
            graph.add_node(node, getattr(self, "_" + node))
        graph.add_edge(START, "resolve")
        graph.add_conditional_edges(
            "resolve", lambda s: "verify" if s.get("status") else "decide"
        )
        graph.add_conditional_edges(
            "decide", lambda s: "verify" if s.get("status") else "validate"
        )
        graph.add_conditional_edges(
            "validate",
            lambda s: (
                "verify"
                if s.get("status")
                else "dispatch"
                if s.get("batch")
                else "decide"
            ),
        )
        graph.add_edge("dispatch", "observe")
        graph.add_conditional_edges(
            "observe", lambda s: "verify" if s.get("status") else "decide"
        )
        graph.add_edge("verify", "finalize")
        graph.add_edge("finalize", END)
        return graph.compile(name="lightning_supervisor")

    async def _resolve(self, run: Run):
        req = run["req"]
        r = resolve(req.message, req.ui, req.previous or {}, req.q.version)
        history = [
            x for x in r.session.get("recent", []) if x.get("line_id") == r.task.line_id
        ][-3:]
        context = (
            ("有关的已确认条件：" + json.dumps(history, ensure_ascii=False) + "\n")
            if history
            else ""
        )
        message = re.sub(
            r"(?i)(?:sk-[a-z0-9_-]+|(?:api[_-]?key|password)\s*[:=]\s*\S+|[a-z]:[\\/]\S+)",
            "[已隐藏]",
            req.message,
        )
        update = {
            "resolution": r,
            "iteration": 0,
            "calls": [],
            "model_calls": 0,
            "messages": [HumanMessage(content=context + "本轮问题：" + message)],
        }
        if r.status:
            update.update(_stop(r.note, r.status))
        elif r.task.intent == "unknown" and self.planner.mode == "rule":
            update.update(_stop(_MISSING, "need_input"))
        return update

    async def _decide(self, run: Run):
        req, task = run["req"], run["resolution"].task
        if run["iteration"] >= req.limit:
            return _stop("已达到最大工具调用轮次，无法继续研判。", "max_iterations")
        update = {"iteration": run["iteration"] + 1, "batch": []}
        try:
            req.remaining(10)
            schedule = steps(task, run["calls"])
            step = next(
                (
                    s
                    for s in schedule
                    if s.name not in {c["tool"] for c in run["calls"]}
                ),
                None,
            )
            update["step"] = step
            if step and step.forced:
                decision = scripted(step)
            elif task.intent == "refuse":
                return {**update, **_stop(_REFUSAL, "refused")}
            else:

                async def predict():
                    async with self._model_slots:
                        update["model_calls"] = run["model_calls"] + int(
                            self.planner.mode == "llm"
                        )
                        return await self.planner.decide(
                            step=step,
                            messages=run["messages"],
                            task=task,
                            refs=_refs(run),
                        )

                decision = await asyncio.wait_for(predict(), timeout=req.remaining(10))
            if not isinstance(decision, AIMessage):
                raise ToolInputError("规划结果类型无效。")
            update["messages"] = [decision]
        except TimeoutError:
            update.update(_stop("规划或请求超时，未完成研判。"))
        except ThunderError as exc:
            update.update(_stop(exc.message))
        except Exception:  # noqa: BLE001 - external SDK details must remain private
            update.update(_stop("规划器暂不可用，未生成研判结论。"))
        return update

    async def _validate(self, run: Run):
        decision, step, req = run["messages"][-1], run["step"], run["req"]
        if decision.tool_calls or decision.invalid_tool_calls:
            try:
                batch = authorize(decision, step, {c["call_id"] for c in run["calls"]})
                return {"batch": batch}
            except ThunderError as exc:
                # Never construct a public TraceStep using an untrusted name or raw model arguments.
                raw = (decision.tool_calls or decision.invalid_tool_calls)[0].get(
                    "name"
                ) or ""
                name = re.sub("[^a-zA-Z0-9_]", "", raw)[:48]
                rejected = {
                    "call_id": uuid4().hex,
                    "iteration": run["iteration"],
                    "denied": True,
                    "tool": name,
                    "result": {"ok": False, "error": exc.message},
                }
                return {**_stop(exc.message), "calls": [*run["calls"], rejected]}
        if step:
            # A premature answer is not evidence. Keep exactly the same permissions and shared budget.
            return {
                "messages": [
                    HumanMessage(content="仍缺少本步的工具证据，请按批准参数调用工具。")
                ]
            }
        try:
            output = json.loads(decision.content)
            if not isinstance(output, dict):
                output = {}
        except (TypeError, ValueError):
            output = {}
        if run["resolution"].task.intent == "unknown":
            if output.get("action") == "propose" and output.get("intent") in (
                "risk",
                "obs",
                "grid",
                "rank",
                "measures",
                "capabilities",
                "refuse",
            ):
                r = resolve(
                    req.message,
                    req.ui,
                    req.previous or {},
                    req.q.version,
                    proposed=output["intent"],
                )
                return {
                    "resolution": r,
                    **(_stop(r.note, r.status) if r.status else {}),
                }
            return _stop(_MISSING, "need_input")
        if (
            output.get("action") == "finish"
            and output.get("refs") == _refs(run)
            and output.get("style") in ("summary", "explain")
        ):
            return {"status": "answered", "style": output["style"]}
        # Deterministic recovery can only render already validated observations.
        return {"status": "answered", "style": "fallback"}

    async def _dispatch(self, run: Run):
        role = run["step"].role
        if role == "supervisor":
            return {
                "results": [
                    await _execute(run["req"], role, run["iteration"], run["batch"][0])
                ]
            }
        output = await self.groups[role].ainvoke(
            {k: run[k] for k in ("req", "iteration", "batch")}
        )
        return {"results": output["results"]}

    async def _observe(self, run: Run):
        calls = list(run["calls"])
        messages, errors = [], []
        for c in run["results"]:
            c["evidence_id"] = "T" + str(len(calls) + 1)
            calls.append(c)
            result = c["result"]
            if not result["ok"]:
                errors.append(result["error"])
            summary = result.get("summary", result.get("error", ""))
            messages.append(
                ToolMessage(
                    content=f"{c['evidence_id']} {summary}"[:1200],
                    name=c["tool"],
                    tool_call_id=c["call_id"],
                )
            )
        update = {"calls": calls, "messages": messages}
        if run["iteration"] >= run["req"].limit:
            update.update(
                _stop("已达到最大工具调用轮次，无法继续研判。", "max_iterations")
            )
        elif errors:
            update.update(
                _stop(
                    "未完成查询。" + " ".join(errors),
                    "refused"
                    if run["resolution"].task.intent == "refuse"
                    else "tool_error",
                )
            )
        return update

    async def _verify(self, run: Run):
        req, r, status = run["req"], run["resolution"], run["status"]
        try:
            answer, selection = _verify(run)
        except (ThunderError, KeyError, TypeError, ValueError):
            answer, selection, status = (
                "证据缺失或与本次查询不符，未生成完整研判。",
                None,
                "tool_error",
            )
        output = _project(run["calls"], req, status == "answered")
        if run.get("style") == "fallback" and output["calls"]:
            output["calls"][-1]["render_fallback"] = (
                "模型未提供合法证据引用，已按本轮查询范围重绘。"
            )
        public = output["steps"]
        output["chat"] = {
            "version": req.q.version,
            "request_id": req.trace_id,
            "trace_id": req.trace_id,
            "planner": self.planner.mode,
            "status": status,
            "iterations": run["iteration"],
            "answer": answer + "\n" + NOTICE,
            "selection": selection,
            "report_id": (output["draft"] or {}).get("report_id"),
            "plan": [LABELS[s["tool"]] for s in public],
            "steps": [s["summary"] for s in public],
            "sources": list(dict.fromkeys(src for s in public for src in s["sources"])),
        }
        focus = (
            {**selection, "version": req.q.version, "trace_id": req.trace_id}
            if selection
            else None
        )
        output.update(
            model_calls=run["model_calls"],
            state=r.complete(status == "answered", focus),
        )
        return {"response": output}

    async def _finalize(self, run: Run):
        return {"response": run["response"]}

    async def chat(
        self,
        q: Queries,
        message: str,
        context: dict | None,
        state: dict,
        trace_id: str,
        deadline: float,
        max_iterations: int = 6,
        *,
        recalled_memories: dict | None = None,
        board_hint: dict | None = None,
        emit=None,
    ) -> dict:
        if self.multi_engine is not None:
            return await self.multi_engine.chat(
                q,
                message,
                context,
                state,
                trace_id,
                deadline,
                recalled_memories=recalled_memories,
                board_hint=board_hint,
                emit=emit,
                max_iterations=min(self.limit, max_iterations),
            )
        req = Request(
            q,
            trace_id,
            deadline - 3,
            message,
            context,
            state,
            min(self.limit, max_iterations),
        )
        run = await self.graph.ainvoke({"req": req}, config={"recursion_limit": 40})
        return run["response"]

    async def report(
        self, q: Queries, params: dict, trace_id: str, deadline: float
    ) -> dict:
        req = Request(q, trace_id, deadline - 3)
        calls = []
        for name, query in (("get_data_capabilities", {}), ("build_report", params)):
            try:
                p = normalize(name, query)
            except ThunderError as exc:
                raise ThunderError(
                    exc.message, code="INVALID_INPUT", status_code=422
                ) from exc
            c = await _execute(
                req, "direct", 0, {"id": uuid4().hex, "name": name, "args": p}
            )
            if not c["result"]["ok"]:
                raise DataNotReadyError(c["result"]["error"])
            c["evidence_id"] = "T" + str(len(calls) + 1)
            calls.append(c)
        return {**_project(calls, req, True), "model_calls": 0, "iterations": 0}


def build_master_graph(planner="rule", **kwargs):
    return LightningAgent(planner=planner, **kwargs).graph
