"""Opt-in bridge for the old synchronous provider protocol. Each request is independent."""

from __future__ import annotations

import asyncio
import time
from uuid import uuid4

from thunder.agent.graph import LightningAgent
from thunder.application.queries import Queries
from thunder.application.turns import execute
from thunder.exceptions import DataNotReadyError, ValidationInputError
from thunder.schemas import AgentChatRequest, AgentChatResponse, AgentTraceStep
from thunder.storage.sqlite import AgentStore

from . import settings
from .routes.sessions import validate


class RealLightningAgentProvider:
    def __init__(self):
        self.queries = Queries.load()
        self.store = AgentStore(settings.db_path())
        self.rule = LightningAgent("rule")
        self.llm = LightningAgent("llm") if settings.planner() == "llm" else None

    def is_llm_configured(self):
        return self.llm is not None

    def chat(self, req: AgentChatRequest) -> AgentChatResponse:
        if req.planner == "mock":
            raise ValidationInputError("当前服务已选择真实工具。")
        if req.planner == "openai" and not self.llm:
            raise DataNotReadyError("外部模型未启用。")
        sid = uuid4().hex
        agent = self.rule if req.planner == "rule" else self.llm or self.rule
        result = asyncio.run(
            execute(
                self.store,
                self.queries,
                agent,
                operation="chat",
                session_id=sid,
                payload={"session_id": sid, "message": req.query.strip()},
                request_id=uuid4().hex,
                started=time.monotonic(),
                validate=validate,
                max_iterations=min(req.max_iterations, 6),
            )
        )
        if result["status"] == "tool_error":
            raise DataNotReadyError(result["answer"])
        pos = result.get("selection") or {}
        trace = self.store.trace(sid, result["trace_id"])["steps"]
        report = self.store.report(sid, result["report_id"]) if result.get("report_id") else None
        return AgentChatResponse(
            answer=result["answer"],
            planner_used=result["planner"],
            is_mock=False,
            status="need_clarification" if result["status"] == "need_input" else result["status"],
            iterations=result["iterations"],
            referenced_time=pos.get("frame_time"),
            referenced_lines=[pos["line_id"]] if pos.get("line_id") else [],
            report_markdown=report["markdown"] if report else None,
            trace=[
                AgentTraceStep(
                    iteration=s["iteration"],
                    tool=s["tool"],
                    ok=s["ok"],
                    summary=s["summary"],
                    latency_ms=s["elapsed_ms"],
                )
                for s in trace
            ],
        )
