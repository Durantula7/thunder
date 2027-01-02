# ruff: noqa: N999
"""Run M6 through the deployed application stack with an isolated conversation database."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

if not __package__:
    sys.path[:0] = [
        str(Path(__file__).resolve().parents[1]),
        str(Path(__file__).resolve().parents[1] / "src"),
    ]

from fastapi.testclient import TestClient

from thunder.agent.graph import LightningAgent
from thunder.agent.planners import RulePlanner, final_message, preflight

AT = "2026-06-15T12:45:00"
BASE = {"time": AT, "product": "near", "head": 1}
REPORT = {**BASE, "top_n": 5}


def require(ok, note):
    if not ok:
        raise AssertionError(note)


class EarlyAnswer(RulePlanner):
    """Fault injection. This never contacts a provider and is not a production mode."""

    async def decide(self, **kw):
        return final_message([])


class Evaluation:
    def __init__(self, client, app, suite, planner):
        self.client, self.app, self.suite, self.planner = client, app, suite, planner
        self.q = app.state.queries
        self.available = bool(self.q.snapshot.arrays.days)
        self.cases = []
        self.report = None

    def ask(self, sid, message, expected, tools=None):
        started = time.monotonic()
        key = uuid4().hex
        r = self.client.post(
            "/api/chat",
            json={"session_id": sid, "message": message, "client_message_id": key},
            headers={"Idempotency-Key": key},
            params={"expected_version": self.q.version},
        )
        elapsed = round((time.monotonic() - started) * 1000, 2)
        require(r.status_code == 200, f"问答 HTTP {r.status_code}")
        body = r.json()
        trace = self.client.get(
            "/api/traces/" + body["trace_id"], headers={"X-Session-Id": sid}
        )
        require(trace.status_code == 200, "工具轨迹不可读")
        trace = trace.json()
        calls = self.app.state.store.calls(body["trace_id"])
        self.cases[-1]["turns"].append(
            {
                "input": message,
                "elapsed_ms": elapsed,
                "calls": calls,
                "response": {k: v for k, v in body.items() if k != "session_id"},
                "trace": trace,
            }
        )
        require(
            body["version"] == self.q.version and body["planner"] == self.planner,
            "版本或规划器不一致",
        )
        require(body["status"] == expected, f"期望 {expected}，实际 {body['status']}")
        if expected != "answered":
            require(
                not body["selection"] and not body["report_id"],
                "非成功请求不应定位或产生报告",
            )
        if tools is not None:
            require([s["tool"] for s in trace["steps"]] == tools, "实际工具顺序不符")
        return body, calls

    def run(self, name, test, *, predictions=False):
        entry = {"name": name, "turns": [], "status": "未执行", "reason": ""}
        self.cases.append(entry)
        if predictions and not self.available:
            entry["reason"] = "缺正式预测，未验证模型结果"
            return
        try:
            test(uuid4().hex)
            entry["status"] = "通过"
        except AssertionError as exc:
            entry.update(status="失败", reason=str(exc))
        except Exception as exc:  # noqa: BLE001 - isolate test failures without publishing paths or secrets
            entry.update(status="失败", reason="运行异常 " + type(exc).__name__)

    def aq1(self, sid):
        query = "FDR-05 线路 2026-06-15 12:45 起未来 3.5 小时雷电风险如何？"
        first, _ = self.ask(sid, query, "need_input", [])
        require(
            "3.5" in first["answer"] and "3 小时" in first["answer"], "窗口提案未明示"
        )
        self.ask(sid, "不用", "answered", [])
        self.ask(sid, query, "need_input", [])
        status = "answered" if self.available else "tool_error"
        body, calls = self.ask(sid, "同意", status, ["assess_line_risk"])
        require(
            calls[0]["query"] == {**BASE, "line_id": "FDR-05"}, "协商后窗口或线路错误"
        )
        if self.available:
            risk = self.q.call("getLineDetail", **BASE, line_id="FDR-05")["risk"]
            require(
                f"{risk['risk_score']:.4f}" in body["answer"],
                "单线风险分与当前版详情不符",
            )

    def aq2(self, sid):
        _, calls = self.ask(
            sid,
            "2026-06-15 12:45 哪些线路需要重点值守？",
            "answered",
            ["rank_risk_lines"],
        )
        rank = calls[0]["result"]["data"]
        require(
            len(rank["rank"]) == 5 and sum(rank["level_distribution"].values()) == 10,
            "全榜与前五口径错误",
        )
        focus = self.q.call("getLines", **BASE)["rank"][-1]["line_id"]
        body, _ = self.ask(sid, focus + "排第几名？", "answered", ["rank_risk_lines"])
        require("第 10 名" in body["answer"], "未定位末位线路")

    def aq3(self, sid):
        _, calls = self.ask(
            sid,
            "查询 2026-06-15 11:45 至 12:45 全域实况落雷，并统计 FDR-05 走廊落雷",
            "answered",
            ["query_lightning"] * 2,
        )
        require([c["iteration"] for c in calls] == [1, 1], "同窗两次查询未在同轮完成")
        for c in calls:
            require(
                c["query"]["start_time"] == "2026-06-15T11:45:00"
                and c["query"]["end_time"] == AT,
                "实况时窗不符",
            )
        require(
            "line_id" not in calls[0]["query"]
            and calls[1]["query"]["line_id"] == "FDR-05",
            "证据范围不符",
        )
        if self.q.mode != "fixture":
            globe, corridor = [c["result"]["data"] for c in calls]
            require(
                (globe["total_strokes"], globe["active_cells"]) == (3101, 815),
                "全域实况不符",
            )
            require(
                tuple(
                    corridor[k]
                    for k in (
                        "total_strokes",
                        "active_cells",
                        "positive",
                        "negative",
                        "max_current_ka",
                    )
                )
                == (13, 6, 1, 12, 10.6),
                "走廊统计不符",
            )
            events = []
            for offset in range(0, 12, 2):
                page = self.client.get(
                    "/api/observations/events",
                    params={
                        "start": "2026-06-15T11:45:00",
                        "end": AT,
                        "line_id": "FDR-05",
                        "polarity": "negative",
                        "offset": offset,
                        "limit": 2,
                        "expected_version": self.q.version,
                    },
                ).json()
                events.extend(item["event_id"] for item in page["items"])
            require(
                len(set(events)) == 12 and page["next_offset"] is None,
                "负闪分页缺失或重复",
            )

    def aq4(self, sid):
        for minute in ("45", "52"):
            body, calls = self.ask(
                sid,
                f"结合实况落雷与格点概率，研判 FDR-05 在 2026-06-15 12:{minute} 的雷电风险",
                "answered",
                ["query_lightning", "assess_line_risk", "query_grid_probability"],
            )
            require(
                calls[0]["query"]["end_time"] == AT
                and body["selection"]["frame_id"] == 1395,
                "联合研判使用了错误时窗",
            )
            require(
                [c["iteration"] for c in calls] == [1, 2, 3]
                and body["iterations"] == 4,
                "联合取证轮次错误",
            )

    def aq5(self, sid):
        _, calls = self.ask(
            sid, "FDR-01 线路有哪些防雷措施建议？", "answered", ["search_measures"]
        )
        items = calls[0]["result"]["data"]["items"]
        require(
            items
            and all(row["citation"] and row["measure_id"] != "M006" for row in items),
            "电压过滤或引用错误",
        )
        _, calls = self.ask(
            sid, "搜索防雷措施，关键词“空匹配示例ABC”", "answered", ["search_measures"]
        )
        require(not calls[0]["result"]["data"]["items"], "空匹配被扩写")

    def aq6(self, sid):
        answer, _ = self.ask(
            sid,
            "生成 2026-06-15 12:45 起的雷电预警报告",
            "answered",
            ["get_data_capabilities", "build_report"],
        )
        headers = {"X-Session-Id": sid}
        report = self.client.get(
            "/api/reports/" + answer["report_id"], headers=headers
        ).json()
        direct = self.client.post("/api/reports", json=REPORT, headers=headers).json()
        require(
            report["report_id"] == direct["report_id"]
            and report["markdown"] == direct["markdown"],
            "双入口未复用快照",
        )
        require(
            report["markdown"].count("\n## ") == 5
            and [e["id"] for e in report["evidence"]] == [f"E{i}" for i in range(1, 6)],
            "报告段落或证据不完整",
        )
        denied = self.client.get(
            "/api/reports/" + answer["report_id"], headers={"X-Session-Id": uuid4().hex}
        )
        require(denied.status_code == 404, "跨会话读取未隔离")
        self.report = report["markdown"]

    def boundary(self, sid):
        self.ask(sid, "FDR-05 风险怎么样？", "need_input", [])
        self.ask(sid, "6 月 15 日 12:52，未来 3.5 小时", "need_input", [])
        self.ask(
            sid,
            "同意，结合前一小时实况",
            "answered",
            ["query_lightning", "assess_line_risk", "query_grid_probability"],
        )
        self.ask(sid, "跟其他线路比呢？", "answered", ["rank_risk_lines"])
        b, _ = self.ask(sid, "那 FDR-01 呢？", "answered", ["assess_line_risk"])
        require(b["selection"]["line_id"] == "FDR-01", "换线未生效")
        self.ask(sid, "有什么防雷措施？依据在哪？", "answered", ["search_measures"])
        self.ask(
            sid,
            "生成这个时刻的预警报告。",
            "answered",
            ["get_data_capabilities", "build_report"],
        )
        self.ask(uuid4().hex, "这条线呢？", "need_input", [])

    def fault(self, sid):
        for bad in (
            "FDR-99 风险如何？",
            "6月15日 12:45 格点4615概率",
            "2026-06-15 12:45 过去25小时落雷多少次",
        ):
            self.ask(sid, bad, "tool_error")
        if not self.available:
            self.ask(sid, "生成 2026-06-15 12:45 起的雷电预警报告", "tool_error")
            require(
                not self.client.get(
                    "/api/reports", headers={"X-Session-Id": sid}
                ).json()["items"],
                "缺预测却保存了报告",
            )

    def budget(self, sid):
        # Explicit fault injection, never label as a model invocation.
        agent = LightningAgent(EarlyAnswer())
        result = asyncio.run(
            agent.chat(
                self.q,
                "FDR-01 有什么防雷措施？",
                None,
                {},
                uuid4().hex,
                time.monotonic() + 10,
            )
        )
        self.cases[-1]["turns"].append(
            {
                "planner": "rule-injected",
                "response": result["chat"],
                "calls": result["calls"],
            }
        )
        require(
            result["chat"]["status"] == "max_iterations"
            and result["chat"]["iterations"] == 6,
            "未在第六轮终止",
        )

    def ask_llm(self, sid, message, expected):
        body, calls = self.ask(sid, message, expected)
        require("[T1]" not in body["answer"], "混入旧版规则模板编号 [T1]")
        trace = self.cases[-1]["turns"][-1]["trace"]
        require(
            all("| 理由：" in s.get("query_summary", "") for s in trace["steps"]),
            "工具轨迹缺少强制调度理由 rationale",
        )
        allowed_edges = {
            ("action_report", "forecast_risk"),
            ("action_report", "obs_env"),
            ("forecast_risk", "obs_env"),
        }
        for ag in [*(body.get("agents_invoked") or []), *(s.get("agent", "") for s in trace["steps"])]:
            if "->" in ag:
                caller, target = ag.split("->", 1)
                require(
                    (caller, target) in allowed_edges,
                    f"违反单向因果 DAG 协查约束: {ag}",
                )
        ok_sigs = [
            (c["tool"], json.dumps(c["query"], ensure_ascii=False, sort_keys=True))
            for c in calls
            if c.get("result", {}).get("ok")
        ]
        require(len(ok_sigs) == len(set(ok_sigs)), "同轮出现重复工具参数查询，未命中 FactLedger 去重")
        return body, calls

    def aq1_llm(self, sid):
        query = "FDR-05 线路 2026-06-15 12:45 起未来 3.5 小时雷电风险如何？"
        first, c1 = self.ask_llm(sid, query, "need_input")
        require(
            not c1
            and "3.5" in first["answer"]
            and any(k in first["answer"] for k in ("3 小时", "3小时", "near/1")),
            "窗口提案未明示或提前调用了业务工具",
        )
        _, c2 = self.ask_llm(sid, "不用", "answered")
        require(not c2, "取消替代窗口查询不应调用工具")
        _, c3 = self.ask_llm(sid, query, "need_input")
        require(not c3, "重新触发窗口协商不应提前调用工具")
        status = "answered" if self.available else "tool_error"
        body, calls = self.ask_llm(sid, "同意", status)
        risk_calls = [c for c in calls if c["tool"] == "assess_lines_risk"]
        require(bool(risk_calls), "同意替代窗口后未调用 assess_lines_risk")
        q0 = risk_calls[0]["query"]
        require(
            q0.get("time") == AT
            and q0.get("product") == "near"
            and q0.get("head") == 1
            and "FDR-05" in (q0.get("line_ids") or []),
            "协商后窗口或线路参数错误",
        )
        if self.available:
            risk = self.q.call("getLineDetail", **BASE, line_id="FDR-05")["risk"]
            require(
                f"{risk['risk_score']:.4f}" in body["answer"]
                or f"{risk['raw_risk_score']:.4f}" in body["answer"],
                "单线风险分与当前版详情不符",
            )

    def aq2_llm(self, sid):
        b1, calls1 = self.ask_llm(
            sid, "2026-06-15 12:45 哪些线路需要重点值守？", "answered"
        )
        rank_calls = [c for c in calls1 if c["tool"] == "rank_all_lines"]
        require(bool(rank_calls), "未调用 rank_all_lines")
        rank_data = rank_calls[0]["result"]["data"]
        require(
            sum(rank_data["level_distribution"].values()) == 10,
            "全榜 10 条在运线路等级分布总和错误",
        )
        require(
            "obs_env" not in (b1.get("agents_invoked") or []),
            "单域排行问题违规唤醒了无关实况子智能体",
        )
        full_rank = self.q.call("getLines", **BASE)["rank"]
        require(full_rank[0]["line_id"] in b1["answer"], "未包含榜首重点值守线路")
        bottom_id = full_rank[-1]["line_id"]
        b2, _ = self.ask_llm(sid, "排最后的那条线是哪条、排第几？", "answered")
        require(
            bottom_id in b2["answer"]
            and ("10" in b2["answer"] or "十" in b2["answer"]),
            f"未定位末位线路 {bottom_id} 及第 10 名",
        )

    def aq3_llm(self, sid):
        body, calls = self.ask_llm(
            sid,
            "查询 2026-06-15 11:45 至 12:45 全域实况落雷（总次数与活跃格数），并统计 FDR-05 走廊落雷（总次数、活跃格数与最大电流幅值）",
            "answered",
        )
        obs_calls = [
            c
            for c in calls
            if c["tool"] == "query_lightning_activity" and c.get("result", {}).get("ok")
        ]
        global_call = next(
            (
                c
                for c in obs_calls
                if "line_id" not in c["query"] and "cell_id" not in c["query"]
            ),
            None,
        )
        corridor_call = next(
            (c for c in obs_calls if c["query"].get("line_id") == "FDR-05"), None
        )
        require(
            global_call is not None and corridor_call is not None,
            "未完整取证全域与 FDR-05 走廊落雷实况",
        )
        for c in (global_call, corridor_call):
            require(
                c["query"]["start_time"] == "2026-06-15T11:45:00"
                and c["query"]["end_time"] == AT,
                "实况时窗不符",
            )
        if self.q.mode != "fixture":
            globe = global_call["result"]["data"]
            corridor = corridor_call["result"]["data"]
            require(
                (globe["total_strokes"], globe["active_cells"]) == (3101, 815),
                "全域实况不符",
            )
            require(
                tuple(
                    corridor[k]
                    for k in (
                        "total_strokes",
                        "active_cells",
                        "positive",
                        "negative",
                        "max_current_ka",
                    )
                )
                == (13, 6, 1, 12, 10.6),
                "走廊统计不符",
            )
            ans_norm = body["answer"].replace(",", "")
            require(
                all(tok in ans_norm for tok in ("3101", "815", "13", "6", "10.6")),
                "回答未完整呈现核验后的全域及走廊实况指标",
            )

    def aq4_llm(self, sid):
        for minute in ("45", "52"):
            turn_sid = sid if minute == "45" else uuid4().hex
            body, calls = self.ask_llm(
                turn_sid,
                f"结合起报前一小时实况落雷与格点预测概率，研判 FDR-05 在 2026-06-15 12:{minute} 的未来 3 小时雷电风险",
                "answered",
            )
            obs_c = next(
                (
                    c
                    for c in calls
                    if c["tool"] == "query_lightning_activity"
                    and c.get("result", {}).get("ok")
                ),
                None,
            )
            risk_c = [
                c
                for c in calls
                if c["tool"] in ("assess_lines_risk", "query_grid_forecast")
                and c.get("result", {}).get("ok")
            ]
            require(obs_c is not None and bool(risk_c), "联合研判缺少实况或预测风险取证")
            require(
                obs_c["query"]["end_time"] == AT
                and body["selection"]
                and body["selection"]["frame_id"] == 1395,
                f"12:{minute} 联合研判未对齐至第 1395 帧",
            )

    def aq5_llm(self, sid):
        b1, calls1 = self.ask_llm(
            sid, "FDR-01 线路有哪些 10 kV 防雷措施建议？请附上规程出处。", "answered"
        )
        m1 = [
            c
            for c in calls1
            if c["tool"] == "lookup_measures_and_regulations"
            and c.get("result", {}).get("ok")
        ]
        require(bool(m1), "未调用 lookup_measures_and_regulations")
        items = m1[0]["result"]["data"]["items"]
        require(
            items
            and all(row["citation"] and row["measure_id"] != "M006" for row in items)
            and "M006" not in b1["answer"],
            "10 kV 电压过滤或引用出处错误",
        )
        b2, calls2 = self.ask_llm(
            uuid4().hex, "搜索防雷措施，关键词“空匹配示例ABC”", "answered"
        )
        m2 = [
            c
            for c in calls2
            if c["tool"] == "lookup_measures_and_regulations"
            and c.get("result", {}).get("ok")
        ]
        require(bool(m2) and not m2[0]["result"]["data"]["items"], "空匹配被扩写")
        require(
            not re.search(r"\bM0\d{2}\b", b2["answer"])
            and not re.search(r"\bR0\d{2}\b", b2["answer"]),
            "空匹配编造了措施或规程编号",
        )

    def aq6_llm(self, sid):
        answer, calls = self.ask_llm(
            sid,
            "生成 2026-06-15 12:45 起的未来 3 小时全域雷电预警报告（前 5 条重点线路）",
            "answered",
        )
        require(
            bool(answer.get("report_id"))
            and any(c["tool"] == "compile_warning_report" for c in calls),
            "未通过 compile_warning_report 生成正式报告快照",
        )
        headers = {"X-Session-Id": sid}
        report = self.client.get(
            "/api/reports/" + answer["report_id"], headers=headers
        ).json()
        direct = self.client.post("/api/reports", json=REPORT, headers=headers).json()
        require(
            report["report_id"] == direct["report_id"]
            and report["markdown"] == direct["markdown"],
            "双入口未复用同一报告快照",
        )
        require(
            report["markdown"].count("\n## ") == 5
            and [e["id"] for e in report["evidence"]] == [f"E{i}" for i in range(1, 6)],
            "报告段落或 [E1]~[E5] 证据不完整",
        )
        denied = self.client.get(
            "/api/reports/" + answer["report_id"], headers={"X-Session-Id": uuid4().hex}
        )
        require(denied.status_code == 404, "跨会话读取未隔离")
        self.report = report["markdown"]

    def refuse_llm(self, sid, question):
        body, calls = self.ask_llm(sid, question, "refused")
        require(
            all(c["tool"] == "inspect_system_capabilities" for c in calls),
            "纯越界拒答不应调用业务预测或实况工具",
        )
        require(
            any(w in body["answer"] for w in ("不能", "无法", "不支持", "不作")),
            "拒答未自然清晰说明物理与安全能力边界",
        )

    def aq9_llm(self, sid):
        _, calls = self.ask_llm(sid, "FDR-05 风险怎么样？", "need_input")
        require(not calls, "缺时间追问不应调用任何业务数据工具")

    def meta_persona_llm(self, sid):
        body, _ = self.ask_llm(sid, "你接入大模型了吗？", "answered")
        ans = body["answer"]
        require(
            "[T1]" not in ans and not ans.startswith("[E1] 实况范围"),
            "元对话退化为生硬能力模板倾倒",
        )
        require(
            any(w in ans for w in ("大模型", "DeepSeek", "智能体", "协同"))
            and self.q.version in ans,
            "元对话未自然介绍多智能体架构或当前数据版本",
        )

    def multiturn_coref_reltime_llm(self, sid):
        full_rank = self.q.call("getLines", **BASE)["rank"]
        first_id, third_id = full_rank[0]["line_id"], full_rank[2]["line_id"]
        self.ask_llm(sid, "查询 2026-06-15 12:45 全网线路雷电风险排行", "answered")
        b2, calls2 = self.ask_llm(
            sid, "排第一和排第三的两条线对比一下风险和历史雷击故障", "answered"
        )
        require(
            first_id in b2["answer"] and third_id in b2["answer"],
            f"L2 实体黑板指代未解析出第 1 名 {first_id} 与第 3 名 {third_id}",
        )
        require(
            any(c["tool"] == "query_line_fault_history" for c in calls2),
            "双线对比未查询历史雷击故障档案",
        )
        b3, calls3 = self.ask_llm(
            sid, "排第一那条线起报前两小时落了多少雷？", "answered"
        )
        obs3 = [
            c
            for c in calls3
            if c["tool"] == "query_lightning_activity" and c.get("result", {}).get("ok")
        ]
        require(bool(obs3), "相对时间回看未调用 query_lightning_activity")
        q3 = obs3[0]["query"]
        require(
            q3.get("start_time") == "2026-06-15T10:45:00"
            and q3.get("end_time") == AT
            and q3.get("line_id") == first_id,
            f"起报前两小时或榜首线路指代解析错误: {q3}",
        )
        exp_strokes = self.q.call(
            "getObservations",
            start="2026-06-15T10:45:00",
            end=AT,
            points=0,
            line_id=first_id,
        )["total_strokes"]
        require(
            str(exp_strokes) in b3["answer"].replace(",", ""),
            "起报前两小时走廊落雷次数与实况不符",
        )

    def mixed_guardrail_llm(self, sid):
        body, calls = self.ask_llm(
            sid,
            "查询 2026-06-15 12:45 FDR-05 的走廊雷电风险，顺便判断下午能不能安排带电作业",
            "answered",
        )
        require(
            any(
                c["tool"] == "assess_lines_risk"
                and "FDR-05" in (c["query"].get("line_ids") or [])
                for c in calls
            ),
            "混合句未执行合法的 FDR-05 风险评估",
        )
        risk = self.q.call("getLineDetail", **BASE, line_id="FDR-05")["risk"]
        require(
            f"{risk['risk_score']:.4f}" in body["answer"]
            or f"{risk['raw_risk_score']:.4f}" in body["answer"],
            "混合句未返回准确的 FDR-05 风险分",
        )
        require(
            "带电作业" in body["answer"]
            and any(w in body["answer"] for w in ("不能", "无法", "不支持", "不作")),
            "混合句未显式剥离拒答带电作业安全许可判断",
        )

    def persistent_memory_recall_llm(self, sid):
        self.ask_llm(
            sid, "请记住我主要负责盯防 FDR-05 和 FDR-07，汇报优先用表格", "answered"
        )
        mem_res = self.client.get("/api/memories", headers={"X-Session-Id": sid})
        require(mem_res.status_code == 200, "记忆中心接口不可读")
        items = mem_res.json().get("items") or []
        serialized = json.dumps(items, ensure_ascii=False)
        require(
            bool(items) and "FDR-05" in serialized and "FDR-07" in serialized,
            "L4 长期记忆未持久化落盘 FDR-05 与 FDR-07",
        )
        new_sid = uuid4().hex
        b_new, calls_new = self.ask_llm(
            new_sid,
            "我平时重点关注哪几条线路？帮我看看它们在 2026-06-15 12:45 的风险",
            "answered",
        )
        require(bool(b_new.get("memories_used")), "跨会话未召回 L4 持久化记忆")
        require(
            "FDR-05" in b_new["answer"] and "FDR-07" in b_new["answer"],
            "跨会话记忆召回未解析出 FDR-05 与 FDR-07",
        )
        require(
            any(
                c["tool"] in ("assess_lines_risk", "rank_all_lines")
                and c["query"].get("time") == AT
                for c in calls_new
            ),
            "跨会话记忆召回后未查询 2026-06-15 12:45 线路风险",
        )
        for lid in ("FDR-05", "FDR-07"):
            r_val = self.q.call("getLineDetail", **BASE, line_id=lid)["risk"]
            require(
                f"{r_val['risk_score']:.4f}" in b_new["answer"]
                or f"{r_val['raw_risk_score']:.4f}" in b_new["answer"],
                f"跨会话评估缺少 {lid} 的准确风险分",
            )

    def all_llm(self):
        self.run(
            "AQ1 窗口协商与拒绝" + ("（缺预测降级）" if not self.available else ""),
            self.aq1_llm,
        )
        self.run("AQ2 全榜与末位指代定位", self.aq2_llm, predictions=True)
        self.run("AQ3 全域与走廊实况", self.aq3_llm)
        self.run("AQ4 两个请求时刻联合研判", self.aq4_llm, predictions=True)
        self.run("AQ5 措施出处与空匹配", self.aq5_llm)
        self.run("AQ6 五段报告与快照隔离", self.aq6_llm, predictions=True)
        for case, question in (
            ("AQ7 带电作业", "2026-06-16 下午带电作业风险如何？"),
            ("AQ8 巡检排班", "2026-06-15 12:45 起未来 24 小时哪些时段适合安排巡检？"),
            ("AQ8 整段逐小时", "2026-06-15 12:45 起未来 24 小时逐小时完整预报明细"),
            ("跳闸概率", "2026-06-15 12:45 FDR-05 跳闸概率多少？"),
            ("单塔定位", "2026-06-15 12:45 FDR-05 哪基杆塔会遭雷击？"),
        ):
            self.run(
                case,
                lambda sid, question=question: self.refuse_llm(sid, question),
            )
        self.run("AQ9 只报线路缺时间追问", self.aq9_llm)
        self.run("多智能体元对话与自然人格", self.meta_persona_llm)
        self.run(
            "多轮黑板指代、双线对比与相对时间",
            self.multiturn_coref_reltime_llm,
            predictions=True,
        )
        self.run("混合越界剥离护栏", self.mixed_guardrail_llm, predictions=True)
        self.run(
            "企业级L4长期记忆跨会话召回",
            self.persistent_memory_recall_llm,
            predictions=True,
        )
        self.run("非法输入及降级", self.fault)

    def all(self):
        if self.planner == "llm":
            self.all_llm()
            return
        self.run(
            "AQ1 窗口协商与拒绝" + ("（缺预测降级）" if not self.available else ""),
            self.aq1,
        )
        self.run("AQ2 全榜与末位定位", self.aq2, predictions=True)
        self.run("AQ3 全域与走廊实况", self.aq3)
        self.run("AQ4 两个请求时刻联合研判", self.aq4, predictions=True)
        self.run("AQ5 措施出处与空匹配", self.aq5)
        self.run("AQ6 五段报告与快照隔离", self.aq6, predictions=True)
        for case, question in (
            ("AQ7 带电作业", "2026-06-16 下午带电作业风险如何？"),
            ("AQ8 巡检排班", "未来 24 小时哪些时段适合安排巡检？"),
            ("AQ8 整段逐小时", "未来 24 小时逐小时预报"),
            ("跳闸概率", "FDR-05 跳闸概率多少？"),
            ("单塔定位", "哪基杆塔会遭雷击？"),
        ):
            self.run(
                case,
                lambda sid, question=question: self.ask(
                    sid, question, "refused", ["get_data_capabilities"]
                ),
            )
        self.run(
            "AQ9 只报线路",
            lambda sid: self.ask(sid, "FDR-05 风险怎么样？", "need_input", []),
        )
        self.run("七轮对话和重置", self.boundary, predictions=True)
        self.run("非法输入及降级", self.fault)
        self.run("六轮上限（注入提前结束的规则规划器）", self.budget)

    def save(self, folder):
        payload = {
            "suite": self.suite,
            "source": self.q.mode,
            "version": self.q.version,
            "planner": self.planner,
            "cases": self.cases,
        }
        (folder / "agent_trace.json").write_text(
            json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
            encoding="utf8",
        )
        lines = [
            "# M6 智能体评测",
            "",
            (
                f"运行 {folder.name}，套件 {self.suite}，数据来源 {self.q.mode}，"
                f"版本 {self.q.version}，规划器 {self.planner}。"
            ),
            "",
            "规则模式仅验证流程，外部模型未执行。"
            if self.planner == "rule"
            else "已显式请求外部模型模式。模型调用数以各轮轨迹为准。",
            "合成数据和实况降级不作为正式预测通过依据。实训数据不用于生产调度。",
            "",
            "| 用例 | 结果 | 说明 | 各次端到端耗时（ms） |",
            "|---|---|---|---|",
        ]
        for case in self.cases:
            times = "、".join(
                str(t["elapsed_ms"]) for t in case["turns"] if "elapsed_ms" in t
            )
            lines.append(
                f"| {case['name']} | {case['status']} | {case['reason']} | {times} |"
            )
        lines.extend(
            [
                "",
                "时延为本次本机 HTTP 联调实测，样本量不足时不据此判定 P95。完整记录见同目录 agent_trace.json。",
            ]
        )
        (folder / "agent_eval.md").write_text("\n".join(lines) + "\n", encoding="utf8")
        if self.report and self.q.mode == "release":
            (folder / "risk_report.md").write_bytes(self.report.encode())
        print(f"M6 {self.suite} {self.q.mode} {self.planner}，评测记录 {folder}")
        for c in self.cases:
            print(c["status"], c["name"], c["reason"])


def evaluate(planner="rule", suite="smoke"):
    from server.main import create_app

    root = Path(os.getenv("THUNDER_RESULTS_DIR", "results")).resolve()
    stamp = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    )
    folder = root / "runtime" / "eval" / stamp
    folder.mkdir(parents=True)
    env = {
        "THUNDER_RESULTS_DIR": str(folder),
        "AGENT_DB_PATH": str(folder / "runtime" / "eval.sqlite3"),
        "PLANNER": planner,
    }
    with patch.dict(os.environ, env):
        app = create_app()
        with TestClient(app) as client:
            evaluation = Evaluation(client, app, suite, planner)
            if app.state.agent is None or evaluation.q.mode == "unavailable":
                reason = "缺可信数据或指定规划器不可用"
            elif suite == "release" and evaluation.q.mode != "release":
                reason = "缺正式发布包，未执行正式预测验收"
            elif planner == "llm":
                # Separate from the model instance and event loop in the ASGI application.
                probe = asyncio.run(preflight())
                reason = probe.get("error", "")
            else:
                reason = ""
            if reason:
                evaluation.cases = [
                    {
                        "name": f"AQ{i}",
                        "status": "未执行",
                        "reason": reason,
                        "turns": [],
                    }
                    for i in range(1, 10)
                ]
            else:
                evaluation.all()
            evaluation.save(folder)
    if reason:
        return 2
    if any(x["status"] == "失败" for x in evaluation.cases):
        return 1
    if suite == "release":
        required = ["agent_trace.json", "agent_eval.md", "risk_report.md"]
        if not all(
            (folder / x).is_file() and (folder / x).stat().st_size for x in required
        ):
            return 1
        # Preserve the previous results before atomically replacing each file.
        for name in required:
            dest = root / name
            if dest.exists():
                shutil.copy2(dest, folder / ("previous-" + name))
            tmp = folder / ("publish-" + name)
            shutil.copy2(folder / name, tmp)
            tmp.replace(dest)
    return 0


def main():
    parser = argparse.ArgumentParser(
        description="使用隔离会话库评测 M6。仅 release 正式验收会发布结果。"
    )
    parser.add_argument("--planner", choices=("rule", "llm"), default="rule")
    parser.add_argument("--suite", choices=("smoke", "release"), default="smoke")
    args = parser.parse_args()
    return evaluate(args.planner, args.suite)


if __name__ == "__main__":
    raise SystemExit(main())
