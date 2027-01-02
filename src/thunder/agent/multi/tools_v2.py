"""Specialist and shared reference tools (v2) with pluggable KnowledgePort and FactLedger dedup."""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Literal, Protocol, runtime_checkable
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from thunder.agent.multi.state import FactLedger
from thunder.application.evidence import (
    LEVELS,
    check_forecast,
    check_observations,
    check_ranking,
    checked,
    conditions,
    distribution_text,
    grid_text,
    line_text,
    measure_text,
    observation_text,
    require,
)
from thunder.application.reports import prepare_report
from thunder.config import (
    DEFAULT_HIST_SLOPE,
    FRAME_SECONDS,
    HIST_FAULT_CAP,
    TIME_MAX_EXCLUSIVE,
    TIME_ORIGIN,
)
from thunder.data.observations import WEATHER
from thunder.exceptions import ThunderError, ToolInputError
from thunder.grid_utils import forecast_window, parse_event_time

VALID_LINE_IDS: frozenset[str] = frozenset(f"FDR-{i:02d}" for i in range(1, 11))
WEATHER_LABELS: dict[str, str] = {
    "precip": "降水(mm)",
    "temp": "气温(℃)",
    "rh": "相对湿度(%)",
    "press": "气压(hPa)",
    "ws": "风速(m/s)",
}

_REPORT_PROGRESS_CVAR: ContextVar[Callable[[dict[str, Any]], Any] | None] = ContextVar(
    "thunder_report_progress_cb", default=None
)


@contextmanager
def bind_report_progress(cb: Callable[[dict[str, Any]], Any] | None):
    token = _REPORT_PROGRESS_CVAR.set(cb)
    try:
        yield
    finally:
        _REPORT_PROGRESS_CVAR.reset(token)


@runtime_checkable
class KnowledgePort(Protocol):
    """Pluggable seam for measure & regulation retrieval (deterministic table now, RAG later)."""

    def search(
        self,
        q: Any,
        *,
        query: str | None = None,
        risk_level: str | None = None,
        line_id: str | None = None,
        reg_id: str | None = None,
        top_k: int = 5,
    ) -> dict: ...


class DefaultTableKnowledgePort:
    """Deterministic structured table lookup over findMeasures + getRegulation (10 kV excludes M006)."""

    def search(
        self,
        q: Any,
        *,
        query: str | None = None,
        risk_level: str | None = None,
        line_id: str | None = None,
        reg_id: str | None = None,
        top_k: int = 5,
    ) -> dict:
        explicit_reg: dict | None = None
        if reg_id is not None:
            item = checked(q, "getRegulation", reg_id=reg_id)
            require(item.get("reg_id") == reg_id, "规程索引与请求编号不符。")
            explicit_reg = {
                k: item[k]
                for k in (
                    "reg_id",
                    "title",
                    "code",
                    "issuer",
                    "year",
                    "relevant_content",
                    "citation",
                )
                if k in item
            }

        measure_params: dict[str, Any] = {
            "top_k": 18 if reg_id is not None else top_k,
        }
        if query is not None:
            measure_params["query"] = query
        if risk_level is not None:
            measure_params["risk_level"] = risk_level
        if line_id is not None:
            measure_params["line_id"] = line_id

        raw = checked(q, "findMeasures", **measure_params)
        items = [
            dict(row)
            for row in raw.get("items", [])
            if row.get("measure_id") != "M006"
        ]
        require(
            all(row.get("measure_id") != "M006" and row.get("citation") for row in items),
            "措施电压等级或原始出处不符合 10 kV 规范要求。",
        )

        if reg_id is not None:
            if query is None and risk_level is None and line_id is None:
                items = [row for row in items if reg_id in row.get("reg_ids", [])]
            else:
                items.sort(key=lambda row: (0 if reg_id in row.get("reg_ids", []) else 1))
        items = items[:top_k]

        reg_id_set = {key for row in items for key in row.get("reg_ids", [])}
        if reg_id is not None:
            reg_id_set.add(reg_id)
        reg_ids = sorted(reg_id_set)

        regulations: list[dict] = []
        for key in reg_ids:
            if explicit_reg is not None and key == explicit_reg["reg_id"]:
                regulations.append(explicit_reg)
                continue
            reg_item = checked(q, "getRegulation", reg_id=key)
            require(reg_item.get("reg_id") == key, "规程索引与措施出处不符。")
            regulations.append(
                {
                    k: reg_item[k]
                    for k in (
                        "reg_id",
                        "title",
                        "code",
                        "issuer",
                        "year",
                        "relevant_content",
                        "citation",
                    )
                    if k in reg_item
                }
            )

        return {
            "items": items,
            "reg_ids": reg_ids,
            "regulations": regulations,
        }


DEFAULT_KNOWLEDGE_PORT = DefaultTableKnowledgePort()


class V2Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class CapabilitiesArgs(V2Arguments):
    pass


class LineProfileArgs(V2Arguments):
    line_ids: list[str] | None = Field(default=None, min_length=1, max_length=10)


class LineFaultHistoryArgs(V2Arguments):
    line_ids: list[str] = Field(min_length=1, max_length=10)


class MeasuresLookupArgs(V2Arguments):
    query: str | None = Field(default=None, max_length=200)
    risk_level: Literal["red", "orange", "yellow", "blue"] | None = None
    line_id: str | None = None
    reg_id: str | None = Field(default=None, max_length=16)
    top_k: int = Field(default=5, ge=1, le=18)


class LightningActivityArgs(V2Arguments):
    start_time: str
    end_time: str | None = None
    line_id: str | None = None
    cell_id: int | None = Field(default=None, ge=0, le=4614)
    polarity: Literal["all", "positive", "negative", "zero"] = "all"
    min_abs_ka: float = Field(default=0.0, ge=0.0, le=500.0)
    top_n: int = Field(default=10, ge=1, le=100)


class CorridorWeatherArgs(V2Arguments):
    start_time: str
    end_time: str | None = None
    line_id: str | None = None
    cell_id: int | None = Field(default=None, ge=0, le=4614)


class GridForecastArgs(V2Arguments):
    time: str
    product: Literal["near", "h1x24", "h3x8"] = "near"
    head: int = 1
    line_id: str | None = None
    cell_id: int | None = Field(default=None, ge=0, le=4614)
    top_n: int = Field(default=10, ge=1, le=100)


class AssessLinesRiskArgs(V2Arguments):
    line_ids: list[str] = Field(min_length=1, max_length=10)
    time: str
    product: Literal["near", "h1x24", "h3x8"] = "near"
    head: int = 1


class RankAllLinesArgs(V2Arguments):
    time: str
    product: Literal["near", "h1x24", "h3x8"] = "near"
    head: int = 1
    top_n: int = Field(default=10, ge=1, le=10)


class RiskTrajectoryArgs(V2Arguments):
    line_id: str | None = None
    start_time: str | None = None
    time: str | None = None
    end_time: str | None = None
    cell_id: int | None = Field(default=None, ge=0, le=4614)
    product: Literal["near", "h1x24", "h3x8"] = "near"
    head: int = 1
    mode: Literal["frames", "leads"] = "frames"


class ForecastVerificationArgs(V2Arguments):
    time: str
    product: Literal["near", "h1x24", "h3x8"] = "near"
    head: int = 1
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)


class CompileReportArgs(V2Arguments):
    time: str
    product: Literal["near", "h1x24", "h3x8"] = "near"
    head: int = 1
    top_n: int = Field(default=5, ge=1, le=10)


@dataclass(frozen=True)
class ToolSpecV2:
    name: str
    label: str
    args_schema: type[V2Arguments]
    description: str
    roles: tuple[str, ...]

    @property
    def args(self) -> type[V2Arguments]:
        return self.args_schema

    def definition(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.args_schema.model_json_schema(),
            },
        }


SPECIALIST_TOOLS: dict[str, tuple[str, ...]] = {
    "supervisor": ("inspect_system_capabilities",),
    "obs_env": (
        "query_lightning_activity",
        "query_corridor_weather",
        "lookup_line_profile",
        "query_line_fault_history",
    ),
    "forecast_risk": (
        "query_grid_forecast",
        "assess_lines_risk",
        "rank_all_lines",
        "query_risk_trajectory",
        "diagnose_forecast_verification",
        "lookup_line_profile",
        "query_line_fault_history",
        "lookup_measures_and_regulations",
    ),
    "action_report": (
        "lookup_measures_and_regulations",
        "lookup_line_profile",
        "query_line_fault_history",
        "compile_warning_report",
    ),
}


def _roles_for(tool_name: str) -> tuple[str, ...]:
    return tuple(role for role, tools in SPECIALIST_TOOLS.items() if tool_name in tools)


ALL_V2_TOOLS: dict[str, ToolSpecV2] = {
    "inspect_system_capabilities": ToolSpecV2(
        name="inspect_system_capabilities",
        label="能力自检",
        args_schema=CapabilitiesArgs,
        description="核实当前数据版本、运行模式、可用预测产品与起报帧范围及系统能力边界。",
        roles=_roles_for("inspect_system_capabilities"),
    ),
    "lookup_line_profile": ToolSpecV2(
        name="lookup_line_profile",
        label="线路台账",
        args_schema=LineProfileArgs,
        description="查阅 1~10 条 10 kV 线路静态台账（电压、长度、杆塔总数、走廊网格分布、静态历史故障计数与加权系数）。",
        roles=_roles_for("lookup_line_profile"),
    ),
    "query_line_fault_history": ToolSpecV2(
        name="query_line_fault_history",
        label="历史故障",
        args_schema=LineFaultHistoryArgs,
        description="批量查询指定线路的历史雷击故障档案明细（故障时间、类型、措施分类、停电时长、影响户数）。",
        roles=_roles_for("query_line_fault_history"),
    ),
    "lookup_measures_and_regulations": ToolSpecV2(
        name="lookup_measures_and_regulations",
        label="措施与规程",
        args_schema=MeasuresLookupArgs,
        description="按风险等级、关键词、线路或规程号检索 10 kV 适用防雷措施及关联规程索引（自动剔除 M006）。",
        roles=_roles_for("lookup_measures_and_regulations"),
    ),
    "query_lightning_activity": ToolSpecV2(
        name="query_lightning_activity",
        label="落雷实况",
        args_schema=LightningActivityArgs,
        description="查询左闭右开时间窗内全域、线路走廊或单格落雷实况统计与热点格，支持极性与电流幅值过滤。",
        roles=_roles_for("query_lightning_activity"),
    ),
    "query_corridor_weather": ToolSpecV2(
        name="query_corridor_weather",
        label="走廊气象",
        args_schema=CorridorWeatherArgs,
        description="聚合线路走廊覆盖网格或单格在指定时段内的小时气象 5 要素均值、极值与缺测比例。",
        roles=_roles_for("query_corridor_weather"),
    ),
    "query_grid_forecast": ToolSpecV2(
        name="query_grid_forecast",
        label="格点预测",
        args_schema=GridForecastArgs,
        description="查询已发布起报帧在全域、线路走廊或单格的校准后未平滑雷电概率统计与热点格。",
        roles=_roles_for("query_grid_forecast"),
    ),
    "assess_lines_risk": ToolSpecV2(
        name="assess_lines_risk",
        label="多线风险评估",
        args_schema=AssessLinesRiskArgs,
        description="对 1~10 条线路执行单线深剖或同帧批量横向风险对比（返回未舍入原分、展示分、等级、暴露塔数及网格权重贡献）。",
        roles=_roles_for("assess_lines_risk"),
    ),
    "rank_all_lines": ToolSpecV2(
        name="rank_all_lines",
        label="全网风险排行",
        args_schema=RankAllLinesArgs,
        description="查询指定起报帧全网 10 条在运线路完整风险排序与红/橙/黄/蓝等级分布。",
        roles=_roles_for("rank_all_lines"),
    ),
    "query_risk_trajectory": ToolSpecV2(
        name="query_risk_trajectory",
        label="风险时序走势",
        args_schema=RiskTrajectoryArgs,
        description="查询单线跨连续起报帧的风险升降走势（mode='frames'）或单帧多预报头峰值窗口概览（mode='leads'）。",
        roles=_roles_for("query_risk_trajectory"),
    ),
    "diagnose_forecast_verification": ToolSpecV2(
        name="diagnose_forecast_verification",
        label="预测校验复盘",
        args_schema=ForecastVerificationArgs,
        description="对历史起报帧开展事后预测校验复盘（TP/FP/FN 与 POD/FAR/CSI/HSS，仅作历史复盘）。",
        roles=_roles_for("diagnose_forecast_verification"),
    ),
    "compile_warning_report": ToolSpecV2(
        name="compile_warning_report",
        label="五段式预警报告",
        args_schema=CompileReportArgs,
        description="编制带 [E1]~[E5] 完整证据快照的全域五段式雷电风险预警报告（仅限用户明确要求生成正式报告时调用）。",
        roles=_roles_for("compile_warning_report"),
    ),
}

V2_TOOL_LABELS: dict[str, str] = {
    name: spec.label for name, spec in ALL_V2_TOOLS.items()
}


def specialist_tool_definitions(role: str) -> list[dict]:
    """Return OpenAI function-calling tool definitions bound to a specialist role."""
    if role not in SPECIALIST_TOOLS:
        raise ValueError(f"未知专家角色：{role}")
    return [ALL_V2_TOOLS[name].definition() for name in SPECIALIST_TOOLS[role]]


def _validate_line_id(lid: str) -> str:
    clean = lid.strip().upper()
    if clean not in VALID_LINE_IDS:
        raise ToolInputError("线路编号应为 FDR-01 至 FDR-10。")
    return clean


def _validate_line_ids(line_ids: list[str]) -> list[str]:
    deduped = list(dict.fromkeys(_validate_line_id(x) for x in line_ids))
    if not deduped:
        raise ToolInputError("请至少提供一条有效线路编号（FDR-01 至 FDR-10）。")
    return deduped


def _format_iso(dt) -> str:
    return dt.isoformat(timespec="milliseconds" if dt.microsecond else "seconds")


def _normalize_window(
    start_raw: str,
    end_raw: str | None,
    *,
    default_hours: int = 1,
    max_hours: int = 24,
    label: str = "实况窗口",
) -> tuple[str, str]:
    start = parse_event_time(start_raw)
    end = (
        parse_event_time(end_raw)
        if end_raw is not None
        else min(start + timedelta(hours=default_hours), TIME_MAX_EXCLUSIVE)
    )
    if (
        not TIME_ORIGIN <= start < end <= TIME_MAX_EXCLUSIVE
        or end - start > timedelta(hours=max_hours)
    ):
        raise ToolInputError(
            f"{label}须在 2026 年 6 月内，开始早于结束，单次最长 {max_hours} 小时。"
        )
    return _format_iso(start), _format_iso(end)


def normalize_v2_args(tool_name: str, args: dict | None) -> dict:
    """Validate and canonicalize v2 tool arguments without touching storage."""
    if tool_name not in ALL_V2_TOOLS:
        raise ToolInputError("未知工具，拒绝执行。")
    spec = ALL_V2_TOOLS[tool_name]
    try:
        parsed = spec.args_schema.model_validate(args or {})
    except ValidationError as exc:
        field_name = str(exc.errors()[0]["loc"][0]) if exc.errors() and exc.errors()[0].get("loc") else ""
        hint = {
            "cell_id": "格点编号应为 0 至 4614 的整数",
            "top_k": "措施检索条数应为 1 至 18 的整数",
            "top_n": "排行或报告条数应为 1 至 10，热点格条数应为 1 至 100",
            "product": "产品必须为 near、h1x24 或 h3x8",
            "line_id": "请提供有效线路编号（FDR-01 至 FDR-10）",
            "line_ids": "请提供 1 至 10 条有效线路编号列表（FDR-01 至 FDR-10）",
            "risk_level": "风险等级必须为 red、orange、yellow 或 blue",
            "polarity": "极性必须为 all、positive、negative 或 zero",
            "min_abs_ka": "电流幅值下限须为 0 至 500 的数值",
            "mode": "轨迹模式必须为 frames 或 leads",
            "threshold": "校验阈值须为 0 至 1 之间的数值",
        }.get(field_name, "请核对必填参数、数据类型、禁止多余字段与合法取值范围")
        raise ToolInputError(f"工具参数无效，{hint}。") from exc

    p = parsed.model_dump(exclude_none=True)

    if "line_id" in p:
        p["line_id"] = _validate_line_id(p["line_id"])
    if "line_ids" in p:
        p["line_ids"] = _validate_line_ids(p["line_ids"])
    if "reg_id" in p:
        p["reg_id"] = p["reg_id"].strip().upper()
    if "min_abs_ka" in p and not math.isfinite(p["min_abs_ka"]):
        raise ToolInputError("电流幅值下限须为有限数值。")
    if "threshold" in p and not math.isfinite(p["threshold"]):
        raise ToolInputError("校验阈值须为有限数值。")

    if tool_name == "query_lightning_activity":
        p["start_time"], p["end_time"] = _normalize_window(
            p["start_time"], p.get("end_time"), default_hours=1, max_hours=24, label="实况窗口"
        )
    elif tool_name == "query_corridor_weather":
        if "line_id" not in p and "cell_id" not in p:
            raise ToolInputError("查询走廊或格点气象须至少提供 line_id 或 cell_id。")
        p["start_time"], p["end_time"] = _normalize_window(
            p["start_time"], p.get("end_time"), default_hours=1, max_hours=72, label="气象查询窗口"
        )
    elif tool_name in {
        "query_grid_forecast",
        "assess_lines_risk",
        "rank_all_lines",
        "diagnose_forecast_verification",
        "compile_warning_report",
    }:
        win = forecast_window(p["time"], p["product"], p["head"])
        p["time"] = win["frame_time"]
    elif tool_name == "query_risk_trajectory":
        anchor = p.pop("time", None) or p.get("start_time")
        if not anchor:
            raise ToolInputError("查询风险走势须提供 start_time（或 time）。")
        if p["mode"] == "frames":
            if "line_id" not in p:
                raise ToolInputError("frames 多帧风险走势模式须指定 line_id。")
            forecast_window(anchor, p["product"], p["head"])
            p["start_time"], p["end_time"] = _normalize_window(
                anchor, p.get("end_time"), default_hours=3, max_hours=24, label="风险走势窗口"
            )
        else:
            win = forecast_window(anchor, p["product"], p["head"])
            p["start_time"] = win["frame_time"]
            p.pop("end_time", None)
            p.pop("head", None)

    return p


def _sources_v2(q: Any, tool_name: str, p: dict, data: dict) -> list[str]:
    is_csv = getattr(q, "mode", None) == "csv" or str(getattr(q, "version", "")).startswith("csv-")

    def table(name: str) -> str:
        return f"{name}.csv" if is_csv else f"tables/{name}.parquet"

    if tool_name == "inspect_system_capabilities":
        return ["results/data_quality.json" if is_csv else "manifest.json"]
    if tool_name == "lookup_line_profile":
        return [table("lines"), table("towers")]
    if tool_name == "query_line_fault_history":
        return [table("faults"), table("lines")]
    if tool_name == "lookup_measures_and_regulations":
        return [table("measures_library"), table("regulations_index")]
    if tool_name == "query_lightning_activity":
        start, end = map(parse_event_time, (p["start_time"], p["end_time"]))
        paths = (
            ["lightning_points_202606.csv"]
            if is_csv
            else [
                f"events/date={day.isoformat()}/part-*.parquet"
                for day in dict.fromkeys((start.date(), (end - timedelta(microseconds=1)).date()))
            ]
        )
        return paths + ([table("towers")] if p.get("line_id") else [])
    if tool_name == "query_corridor_weather":
        return [table("weather_1h_2km")] + ([table("towers")] if p.get("line_id") else [])
    if tool_name == "query_risk_trajectory":
        day = p["start_time"][:10]
        paths = ["manifest.json", f"predictions/{p['product']}/{day}.npy"]
        if p.get("line_id"):
            paths.extend([table("lines"), table("towers")])
        return paths
    if tool_name == "diagnose_forecast_verification":
        paths = ["manifest.json", f"predictions/{p['product']}/{p['time'][:10]}.npy"]
        ver = data.get("verification")
        if isinstance(ver, dict) and ver.get("label_source"):
            paths.append(ver["label_source"])
        return paths

    day = p["time"][:10]
    paths = ["manifest.json", f"predictions/{p['product']}/{day}.npy"]
    if (
        p.get("line_id")
        or p.get("line_ids")
        or tool_name in {"rank_all_lines", "assess_lines_risk", "compile_warning_report"}
    ):
        paths.extend([table("lines"), table("towers")])
    if tool_name == "compile_warning_report":
        paths.extend([table("measures_library"), table("regulations_index")])
    return paths


def _run_tool_v2(
    q: Any,
    tool_name: str,
    p: dict,
    *,
    trace_id: str,
    call_id: str,
    knowledge_port: KnowledgePort,
    on_report_progress: Callable[[dict[str, Any]], Any] | None = None,
) -> tuple[dict, str, list[str], str | None, list[dict] | None, dict | None, set[str], set[str]]:
    caveats = ["2 km 教学脱敏样本，不作生产调度、带电作业许可或单塔落雷定位。"]
    model_version: str | None = None
    public_regs: list[dict] | None = None
    draft_report: dict | None = None
    extra_measures: set[str] = set()
    extra_regs: set[str] = set()

    if tool_name == "inspect_system_capabilities":
        cap = checked(q, "getCapabilities")
        meta = checked(q, "getMeta")
        ranges: dict[str, list[list[str]]] = {}
        if cap.get("registered_products"):
            by_product: dict[str, list[int]] = {}
            for entry in meta.get("products", []):
                by_product.setdefault(entry["product"], []).extend(entry["frame_ids"])
            for prod, indices in by_product.items():
                periods: list[list[int]] = []
                for idx in sorted(set(indices)):
                    if not periods or idx != periods[-1][1] + 1:
                        periods.append([idx, idx])
                    else:
                        periods[-1][1] = idx
                ranges[prod] = [
                    [
                        (TIME_ORIGIN + timedelta(seconds=i * FRAME_SECONDS)).isoformat()
                        for i in pair
                    ]
                    for pair in periods
                ]
        data = {
            **cap,
            "version": q.version,
            "mode": getattr(q, "mode", "unknown"),
            "shape": meta.get("shape", [65, 71]),
            "line_ids": sorted(line["line_id"] for line in meta.get("lines", [])),
            "available_forecasts": ranges,
            "features": meta.get("features", []),
            "contract_version": meta.get("contract_version", "1.1.0"),
        }
        products_str = "、".join(data["registered_products"]) or "无可用预测产品"
        summary = (
            f"数据版 {q.version}（模式 {data['mode']}），实况范围 "
            f"[{data['observation_start']}, {data['observation_end']})，单次最长 {data['max_observation_hours']} 小时；"
            f"已发布产品：{products_str}；支持 {'、'.join(data['supported'])}；"
            f"不支持 {'、'.join(data['unsupported'])}。"
        )

    elif tool_name == "lookup_line_profile":
        meta = checked(q, "getMeta")
        raw_lines = {row["line_id"]: row for row in meta.get("lines", [])}
        require(bool(raw_lines), "未加载线路静态台账。")
        target_ids = p.get("line_ids") or sorted(raw_lines)
        items = []
        for lid in target_ids:
            require(lid in raw_lines, f"台账缺少线路 {lid}。")
            row = raw_lines[lid]
            counts = Counter(t["cell_id"] for t in row.get("towers", []))
            corridor_cells = sorted(counts)
            hist_cnt = int(row.get("historical_fault_count") or 0)
            v_kv = float(row.get("voltage_kv") or 10.0)
            v_factor = round(v_kv / 10.0, 4)
            h_factor = round(
                1.0 + min(max(hist_cnt, 0), HIST_FAULT_CAP) * DEFAULT_HIST_SLOPE, 4
            )
            items.append(
                {
                    "line_id": lid,
                    "status": row.get("status", "在运"),
                    "voltage_kv": v_kv,
                    "network_length_km": float(row.get("network_length_km") or 0.0),
                    "tower_count": int(row["tower_count"]),
                    "corridor_cell_count": len(corridor_cells),
                    "corridor_cells": corridor_cells,
                    "cell_tower_counts": [
                        {"cell_id": cid, "tower_count": counts[cid]} for cid in corridor_cells
                    ],
                    "historical_fault_count": hist_cnt,
                    "voltage_factor": v_factor,
                    "history_factor": h_factor,
                }
            )
        data = {"count": len(items), "profiles": items}
        brief = "；".join(
            f"{x['line_id']}（{x['voltage_kv']:g}kV，{x['network_length_km']:g}km，"
            f"{x['tower_count']}基塔覆盖{x['corridor_cell_count']}格，历史故障{x['historical_fault_count']}次，历史系数{x['history_factor']:g}）"
            for x in items
        )
        summary = f"已查阅 {len(items)} 条线路台账：{brief}。"

    elif tool_name == "query_line_fault_history":
        by_line = []
        flat_items = []
        for lid in p["line_ids"]:
            res = checked(q, "getLineFaults", line_id=lid)
            require(res.get("line_id") == lid, "历史故障档案与目标线路不一致。")
            faults = list(res.get("items", []))
            by_line.append({"line_id": lid, "fault_count": len(faults), "items": faults})
            for f_row in faults:
                flat_items.append({"line_id": lid, **f_row})
        data = {
            "line_ids": p["line_ids"],
            "total_faults": len(flat_items),
            "by_line": by_line,
            "faults": flat_items,
        }
        parts = [
            f"{entry['line_id']} 历史故障 {entry['fault_count']} 起"
            + (
                "（"
                + "、".join(
                    f"{r['fault_time'][:10]} {r['fault_type']}" for r in entry["items"][:3]
                )
                + "）"
                if entry["items"]
                else ""
            )
            for entry in by_line
        ]
        summary = "；".join(parts) + "。"

    elif tool_name == "lookup_measures_and_regulations":
        found = knowledge_port.search(
            q,
            query=p.get("query"),
            risk_level=p.get("risk_level"),
            line_id=p.get("line_id"),
            reg_id=p.get("reg_id"),
            top_k=p["top_k"],
        )
        items = [
            row for row in found.get("items", []) if row.get("measure_id") != "M006"
        ]
        regs = list(found.get("regulations", []))
        reg_ids = sorted(
            {
                *found.get("reg_ids", []),
                *(r["reg_id"] for r in regs if "reg_id" in r),
            }
        )
        public_regs = [
            {"reg_id": r["reg_id"], "title": r["title"], "code": r["code"]}
            for r in regs
            if {"reg_id", "title", "code"} <= r.keys()
        ]
        for row in items:
            if row.get("measure_id"):
                extra_measures.add(row["measure_id"])
        extra_regs.update(reg_ids)
        data = {
            "items": items,
            "reg_ids": reg_ids,
            "regulations": regs,
        }
        if p.get("risk_level"):
            caveats.append("风险等级与措施映射属于项目研判规则，不代表规程直接规定。")
        if items:
            summary = "\n".join(measure_text(item) for item in items)
        elif regs:
            summary = "已检索规程索引：" + "；".join(
                f"{r['reg_id']} {r['code']}《{r['title']}》" for r in regs
            ) + "。"
        else:
            summary = "措施库与规程索引无匹配结果，未补写条文。"

    elif tool_name == "query_lightning_activity":
        obs_kwargs: dict[str, Any] = {
            "start": p["start_time"],
            "end": p["end_time"],
            "points": 0,
            "polarity": p["polarity"],
            "min_abs_ka": p["min_abs_ka"],
        }
        if "line_id" in p:
            obs_kwargs["line_id"] = p["line_id"]
        if "cell_id" in p:
            obs_kwargs["cell_id"] = p["cell_id"]
        row = checked(q, "getObservations", **obs_kwargs)
        check_observations(row, p["start_time"], p["end_time"], p.get("line_id"))
        hotspots = sorted(
            row["cells"], key=lambda x: (-x["count"], x["cell_id"])
        )[: p["top_n"]]
        data = {
            "start_time": p["start_time"],
            "end_time": p["end_time"],
            "line_id": p.get("line_id"),
            "cell_id": p.get("cell_id"),
            "polarity": p["polarity"],
            "min_abs_ka": p["min_abs_ka"],
            "total_strokes": row["total_strokes"],
            "active_cells": row["active_cells"],
            "positive": row["positive"],
            "negative": row["negative"],
            "zero": row.get("zero", 0),
            "max_current_ka": row["max_abs_ka"],
            "positive_max_abs_ka": row.get("positive_max_abs_ka"),
            "negative_max_abs_ka": row.get("negative_max_abs_ka"),
            "frames": row["frames"],
            "hotspots": hotspots,
        }
        caveats.append("按事件毫秒左闭右开筛选入格实况，线路走廊按唯一网格去重。")
        filter_note = ""
        if p["polarity"] != "all" or p["min_abs_ka"] > 0:
            filter_note = f"（筛选条件：polarity={p['polarity']}，min_abs_ka={p['min_abs_ka']:g}）"
        summary = observation_text(data, p) + filter_note

    elif tool_name == "query_corridor_weather":
        if "line_id" in p:
            meta = checked(q, "getMeta")
            line_map = {row["line_id"]: row for row in meta.get("lines", [])}
            require(p["line_id"] in line_map, f"台账缺少线路 {p['line_id']}。")
            corridor_cells = sorted(
                {t["cell_id"] for t in line_map[p["line_id"]].get("towers", [])}
            )
            require(bool(corridor_cells), f"线路 {p['line_id']} 无关联网格。")
            if "cell_id" in p:
                if p["cell_id"] not in corridor_cells:
                    raise ToolInputError(
                        f"格点 {p['cell_id']} 不在线路 {p['line_id']} 的走廊网格内。"
                    )
                target_cells = [p["cell_id"]]
            else:
                target_cells = corridor_cells
        else:
            target_cells = [p["cell_id"]]

        all_rows: list[dict] = []
        for cid in target_cells:
            offset = 0
            while True:
                w_call: dict[str, Any] = {
                    "start": p["start_time"],
                    "end": p["end_time"],
                    "cell_id": cid,
                }
                if offset:
                    w_call["offset"] = offset
                res = checked(q, "getWeather", **w_call)
                all_rows.extend(res.get("items", []))
                next_offset = res.get("next_offset")
                if next_offset is None:
                    break
                offset = int(next_offset)

        total_slots = len(all_rows)
        elements: dict[str, dict[str, float | int | None]] = {}
        elem_notes: list[str] = []
        for elem in WEATHER:
            vals = [
                float(r[elem])
                for r in all_rows
                if r.get(elem) is not None and math.isfinite(float(r[elem]))
            ]
            observed_count = len(vals)
            if observed_count == 0 or total_slots == 0:
                elements[elem] = {
                    "mean": None,
                    "min": None,
                    "max": None,
                    "observed_count": 0,
                    "total_slots": total_slots,
                    "missing_ratio": 1.0,
                }
                elem_notes.append(f"{WEATHER_LABELS[elem]} 100%缺测(null)")
            else:
                mean_val = round(math.fsum(vals) / observed_count, 4)
                min_val = round(min(vals), 4)
                max_val = round(max(vals), 4)
                miss_ratio = round((total_slots - observed_count) / total_slots, 4)
                elements[elem] = {
                    "mean": mean_val,
                    "min": min_val,
                    "max": max_val,
                    "observed_count": observed_count,
                    "total_slots": total_slots,
                    "missing_ratio": miss_ratio,
                }
                elem_notes.append(
                    f"{WEATHER_LABELS[elem]}均值 {mean_val:g}（区间 [{min_val:g}, {max_val:g}]，缺测率 {miss_ratio:.1%}）"
                )

        scope_label = (
            f"{p['line_id']} 走廊（{len(target_cells)} 格）"
            if "line_id" in p and "cell_id" not in p
            else f"格点 {target_cells[0]}"
        )
        data = {
            "start_time": p["start_time"],
            "end_time": p["end_time"],
            "line_id": p.get("line_id"),
            "cell_id": p.get("cell_id"),
            "cell_ids": target_cells,
            "cell_count": len(target_cells),
            "hour_timestamps": sorted({r["time"] for r in all_rows if "time" in r}),
            "total_slots": total_slots,
            "elements": elements,
        }
        caveats.append("小时气象存在客观缺测；全缺测要素保持 null，绝不补 0。")
        summary = (
            f"{scope_label} [{p['start_time']}, {p['end_time']}) 小时气象（共 {total_slots} 个格点时次）："
            + "；".join(elem_notes)
            + "。"
        )

    elif tool_name == "query_grid_forecast":
        raw = checked(q, "getGridStats", **p)
        win = check_forecast(raw, p)
        model_version = raw["model_version"]
        data = {**raw, **win}
        caveats.append("使用校准后未平滑概率，不同预报窗口概率不能直接累加。")
        summary = grid_text(data, p)

    elif tool_name == "assess_lines_risk":
        items = []
        win: dict[str, Any] = {}
        for lid in p["line_ids"]:
            call_params = {
                "time": p["time"],
                "product": p["product"],
                "head": p["head"],
                "line_id": lid,
            }
            detail = checked(q, "getLineDetail", **call_params)
            win = check_forecast(detail, call_params, model=model_version)
            model_version = detail["model_version"]
            risk = detail["risk"]
            require(risk["line_id"] == lid, "单线风险证据与目标线路不一致。")
            items.append(
                {
                    "line_id": lid,
                    "raw_risk_score": risk["raw_risk_score"],
                    "risk_score": risk["risk_score"],
                    "risk_level": risk["risk_level"],
                    "risk_level_cn": LEVELS[risk["risk_level"]],
                    "exposed_towers": risk["exposed_towers"],
                    "tower_count": risk["tower_count"],
                    "tower_prob_mean": risk["tower_prob_mean"],
                    "voltage_factor": detail["voltage_factor"],
                    "history_factor": detail["history_factor"],
                    "corridor_cells": detail.get("corridor_cells", []),
                    "contributions": detail.get("contributions", []),
                }
            )
        items.sort(key=lambda r: (-r["raw_risk_score"], r["line_id"]))
        data = {
            **win,
            "model_version": model_version,
            "line_ids": p["line_ids"],
            "items": items,
            "verdict": "按逐塔概率均值 × 电压系数 × 台账历史系数计算，严格以未舍入原分（raw_risk_score）排序与定级。",
        }
        caveats.append("风险分仅作线路走廊风险排序，不代表跳闸概率。")
        summary = (
            f"起报 {win['frame_time']}（{p['product']}/{p['head']}，有效窗 [{win['valid_start']}, {win['valid_end']})）"
            + "；".join(
                f"{line_text(item).rstrip('。')}（未舍入原分 {item['raw_risk_score']:.6f}）"
                for item in items
            )
            + "。"
        )

    elif tool_name == "rank_all_lines":
        call_params = {"time": p["time"], "product": p["product"], "head": p["head"]}
        raw = checked(q, "getLines", **call_params)
        win = check_forecast(raw, call_params)
        check_ranking(raw)
        model_version = raw["model_version"]
        full_rank = raw["rank"]
        top_slice = full_rank[: p["top_n"]]
        lines_by_level = {
            lvl: [r["line_id"] for r in full_rank if r["risk_level"] == lvl]
            for lvl in ("red", "orange", "yellow", "blue")
        }
        data = {
            **raw,
            **win,
            "rank": top_slice,
            "items": full_rank,
            "bottom_line": full_rank[-1],
            "lines_by_level": lines_by_level,
        }
        caveats.append("等级分布按全部 10 条在运线路统计，按未舍入原分降序、同分按线路号升序。")
        top_text = "；".join(
            f"第{idx}名 {line_text(row).rstrip('。')}"
            for idx, row in enumerate(top_slice, 1)
        )
        summary = (
            f"起报 {win['frame_time']}（{p['product']}/{p['head']}）全网等级分布："
            f"{distribution_text(raw['level_distribution'])}。前 {len(top_slice)} 名：{top_text}。"
        )

    elif tool_name == "query_risk_trajectory":
        if p["mode"] == "frames":
            res = checked(
                q,
                "getLineTrend",
                line_id=p["line_id"],
                start=p["start_time"],
                end=p["end_time"],
                product=p["product"],
                head=p["head"],
            )
            require(res.get("line_id") == p["line_id"], "风险走势线路编号不一致。")
            points = []
            valid_pts = []
            for pt in res.get("items", []):
                risk = pt.get("risk")
                if pt.get("model_version") and model_version is None:
                    model_version = pt["model_version"]
                compact = {
                    "frame_id": pt["frame_id"],
                    "frame_time": pt["frame_time"],
                    "valid_start": pt["valid_start"],
                    "valid_end": pt["valid_end"],
                    "model_version": pt.get("model_version"),
                    "raw_risk_score": risk["raw_risk_score"] if risk else None,
                    "risk_score": risk["risk_score"] if risk else None,
                    "risk_level": risk["risk_level"] if risk else None,
                    "exposed_towers": risk["exposed_towers"] if risk else None,
                    "tower_count": risk["tower_count"] if risk else None,
                    "reason": pt.get("reason"),
                }
                points.append(compact)
                if risk is not None:
                    valid_pts.append(compact)

            peak = (
                max(valid_pts, key=lambda x: x["raw_risk_score"]) if valid_pts else None
            )
            trough = (
                min(valid_pts, key=lambda x: x["raw_risk_score"]) if valid_pts else None
            )
            delta = (
                round(valid_pts[-1]["raw_risk_score"] - valid_pts[0]["raw_risk_score"], 6)
                if len(valid_pts) >= 2
                else 0.0
            )
            direction = (
                "rising" if delta > 0.01 else "falling" if delta < -0.01 else "steady"
            )
            data = {
                "mode": "frames",
                "line_id": p["line_id"],
                "product": p["product"],
                "head": p["head"],
                "start_time": p["start_time"],
                "end_time": p["end_time"],
                "model_version": model_version,
                "frame_count": len(points),
                "available_frame_count": len(valid_pts),
                "trend_direction": direction,
                "delta_raw_score": delta,
                "peak_frame": peak,
                "trough_frame": trough,
                "points": points,
            }
            if valid_pts and peak and trough:
                summary = (
                    f"{p['line_id']} 在 [{p['start_time']}, {p['end_time']}) 共 {len(valid_pts)}/{len(points)} 帧可用："
                    f"首帧 {valid_pts[0]['risk_score']:.4f}（{LEVELS[valid_pts[0]['risk_level']]}色）→ "
                    f"末帧 {valid_pts[-1]['risk_score']:.4f}（{LEVELS[valid_pts[-1]['risk_level']]}色），"
                    f"峰值出现在 {peak['frame_time']}（{peak['risk_score']:.4f}，{LEVELS[peak['risk_level']]}色）。"
                )
            else:
                summary = f"{p['line_id']} 在 [{p['start_time']}, {p['end_time']}) 内无已发布预测帧。"
        else:
            lead_kwargs: dict[str, Any] = {
                "time": p["start_time"],
                "product": p["product"],
            }
            if "line_id" in p:
                lead_kwargs["line_id"] = p["line_id"]
            if "cell_id" in p:
                lead_kwargs["cell_id"] = p["cell_id"]
            res = checked(q, "getLeads", **lead_kwargs)
            model_version = res.get("model_version")
            lead_items = list(res.get("items", []))
            require(bool(lead_items), "未取得多预报头概览数据。")
            valid_max = [x for x in lead_items if x.get("prob_max") is not None]
            valid_mean = [x for x in lead_items if x.get("prob_mean") is not None]
            peak_max = max(valid_max, key=lambda x: x["prob_max"]) if valid_max else lead_items[0]
            peak_mean = max(valid_mean, key=lambda x: x["prob_mean"]) if valid_mean else lead_items[0]
            max_range = (
                [min(x["prob_max"] for x in valid_max), max(x["prob_max"] for x in valid_max)]
                if valid_max
                else [None, None]
            )
            mean_range = (
                [min(x["prob_mean"] for x in valid_mean), max(x["prob_mean"] for x in valid_mean)]
                if valid_mean
                else [None, None]
            )
            above_threshold = [
                x
                for x in valid_max
                if x.get("threshold") is not None and x["prob_max"] >= x["threshold"]
            ]
            top_windows = sorted(
                valid_max, key=lambda x: (-x["prob_max"], x["head"])
            )[:3]
            omit_hourly = p["product"] == "h1x24"
            data = {
                "mode": "leads",
                "frame_id": res["frame_id"],
                "frame_time": res["frame_time"],
                "product": p["product"],
                "line_id": p.get("line_id"),
                "cell_id": p.get("cell_id"),
                "model_version": model_version,
                "head_count": len(lead_items),
                "horizon_start": lead_items[0]["valid_start"],
                "horizon_end": lead_items[-1]["valid_end"],
                "peak_by_prob_max": peak_max,
                "peak_by_prob_mean": peak_mean,
                "prob_max_range": max_range,
                "prob_mean_range": mean_range,
                "heads_above_threshold_count": len(above_threshold),
                "top_windows": top_windows,
                "hourly_table_omitted": omit_hourly,
            }
            if not omit_hourly:
                data["segments"] = lead_items
            else:
                caveats.append("h1x24 仅提供多头峰值窗口与区间概览，不倾倒 24 小时逐时明细表。")
            scope_text = p.get("line_id") or (
                f"格点 {p['cell_id']}" if "cell_id" in p else "全域"
            )
            summary = (
                f"起报 {res['frame_time']}（{p['product']} 共 {len(lead_items)} 个预报头，{scope_text}）："
                f"峰值概率窗口 [{peak_max['valid_start']}, {peak_max['valid_end']})（head={peak_max['head']}，"
                f"峰值 {peak_max['prob_max']:.4%}，均值 {peak_max['prob_mean']:.4%}），"
                f"达到阈值共 {len(above_threshold)} 个头。"
            )

    elif tool_name == "diagnose_forecast_verification":
        res = checked(q, "verifyForecast", **p)
        check_forecast(res, p)
        win = forecast_window(p["time"], p["product"], p["head"])
        model_version = res["model_version"]
        data = {
            **res,
            **win,
            "retrospective_only": True,
            "disclaimer": "事后预测校验指标仅供历史复盘诊断，不参与起报时刻实时风险定级。",
        }
        caveats.append("校验指标属于事后复盘，绝不可混入起报时刻实时预警结论。")
        ver = res.get("verification")
        if ver:
            pod_s = f"{ver['pod']:.4f}" if ver.get("pod") is not None else "null"
            far_s = f"{ver['far']:.4f}" if ver.get("far") is not None else "null"
            csi_s = f"{ver['csi']:.4f}" if ver.get("csi") is not None else "null"
            summary = (
                f"起报 {win['frame_time']}（{p['product']}/{p['head']}，阈值 {res['threshold']:g}，模式 {res['mode']}）"
                f"事后校验：TP={ver['tp']}，FP={ver['fp']}，FN={ver['fn']}，"
                f"POD={pod_s}，FAR={far_s}，CSI={csi_s}（仅作历史复盘）。"
            )
        else:
            summary = (
                f"起报 {win['frame_time']}（{p['product']}/{p['head']}）"
                + (res.get("reason") or "缺少有效标签，暂不可校验。")
            )

    else:
        # compile_warning_report
        progress_cb = (
            on_report_progress
            if on_report_progress is not None
            else _REPORT_PROGRESS_CVAR.get()
        )
        draft_report, facts = prepare_report(
            q, p, trace_id, call_id, on_progress=progress_cb
        )
        model_version = draft_report.get("model_version")
        e4_rank = facts.get("E4", {}).get("data", {}).get("rank") or []
        e5_groups = facts.get("E5", {}).get("data") or {}
        for grp_rows in e5_groups.values():
            if isinstance(grp_rows, list):
                for r_item in grp_rows:
                    mid = r_item.get("measure_id")
                    if mid and mid != "M006":
                        extra_measures.add(mid)
        for mid_match in re.findall(r"(?<![A-Za-z0-9])M\d{3}(?![0-9])", draft_report.get("markdown", "")):
            if mid_match != "M006":
                extra_measures.add(mid_match)

        last_ev = (draft_report.get("evidence") or [{}])[-1]
        if last_ev.get("regulations"):
            public_regs = list(last_ev["regulations"])
        for rid in last_ev.get("reg_ids") or []:
            extra_regs.add(rid)

        data = {
            "report_id": draft_report["report_id"],
            "frame_id": draft_report["frame_id"],
            "frame_time": draft_report["frame_time"],
            "product": draft_report["product"],
            "head": draft_report["head"],
            "model_version": model_version,
            "top_n": p["top_n"],
            "top_line": e4_rank[0]["line_id"] if e4_rank else None,
            "markdown": draft_report["markdown"],
            "evidence": draft_report["evidence"],
        }
        if e4_rank:
            data["rank"] = e4_rank
            data["level_distribution"] = facts["E4"]["data"]["level_distribution"]
        summary = (
            f"已编制起报 {draft_report['frame_time']}（{draft_report['product']}/{draft_report['head']}）"
            f"全域五段式雷电风险预警报告（前 {p['top_n']} 条重点线路，含 [E1]~[E5] 完整证据链）。"
        )

    return (
        data,
        summary[:1200],
        caveats,
        model_version,
        public_regs,
        draft_report,
        extra_measures,
        extra_regs,
    )


def execute_v2_tool(
    q: Any,
    ledger: FactLedger,
    *,
    agent_name: str,
    iteration: int,
    tool_name: str,
    args: dict | None = None,
    trace_id: str = "",
    call_id: str = "",
    knowledge_port: KnowledgePort | None = None,
    rationale: str | None = None,
    on_report_progress: Callable[[dict[str, Any]], Any] | None = None,
) -> dict:
    """Validate, deduplicate against FactLedger, execute against Queries, and register facts."""
    cid = call_id or uuid4().hex
    started = time.monotonic()
    safe_args = args if isinstance(args, dict) else {}

    try:
        if tool_name not in ALL_V2_TOOLS:
            raise ToolInputError("未知工具，拒绝执行。")

        effective_role = agent_name.split("->")[-1].strip()
        if effective_role == "orchestrator":
            effective_role = "supervisor"
        if (
            effective_role != "direct"
            and effective_role in SPECIALIST_TOOLS
            and tool_name not in SPECIALIST_TOOLS[effective_role]
        ):
            raise ToolInputError(f"智能体 {agent_name} 无权调用工具 {tool_name}。")

        normalized_args = normalize_v2_args(tool_name, safe_args)

        cached = ledger.find_cached(tool_name, normalized_args)
        if cached is not None:
            return {
                "call_id": cid,
                "evidence_id": cached.evidence_id,
                "deduplicated": True,
                "tool": tool_name,
                "query": normalized_args,
                "result": {
                    "ok": True,
                    "tool": tool_name,
                    "query": normalized_args,
                    "data": cached.data,
                    "sources": cached.sources,
                    "summary": cached.summary,
                },
            }

        port = knowledge_port if knowledge_port is not None else DEFAULT_KNOWLEDGE_PORT
        (
            data,
            summary,
            caveats,
            model_version,
            public_regs,
            draft_report,
            extra_measures,
            extra_regs,
        ) = _run_tool_v2(
            q,
            tool_name,
            normalized_args,
            trace_id=trace_id,
            call_id=cid,
            knowledge_port=port,
            on_report_progress=on_report_progress,
        )
        tool_sources = _sources_v2(q, tool_name, normalized_args, data)
        elapsed_ms = round((time.monotonic() - started) * 1000, 3)

        q_summary = conditions(normalized_args)
        if rationale:
            q_summary = f"{q_summary} | 理由：{rationale}"[:600]

        entry = ledger.register(
            tool=tool_name,
            agent=agent_name,
            query=normalized_args,
            sources=tool_sources,
            summary=summary,
            data=data,
            iteration=iteration,
            trace_id=trace_id,
            call_id=cid,
            elapsed_ms=elapsed_ms,
            model_version=model_version,
            regulations=public_regs,
            draft_report=draft_report,
            query_summary=q_summary,
        )
        if extra_measures:
            ledger.allowed_measures.update(m for m in extra_measures if m != "M006")
        if extra_regs:
            ledger.allowed_regs.update(extra_regs)

        return {
            "call_id": cid,
            "iteration": iteration,
            "agent": agent_name,
            "evidence_id": entry.evidence_id,
            "deduplicated": False,
            "tool": tool_name,
            "query": normalized_args,
            "draft": draft_report,
            "elapsed_ms": elapsed_ms,
            "result": {
                "ok": True,
                "tool": tool_name,
                "query": normalized_args,
                "data": data,
                "sources": tool_sources,
                "caveats": caveats,
                "summary": summary,
            },
        }
    except ThunderError as exc:
        err_msg = exc.message
    except ValidationError:
        err_msg = "工具参数校验失败，请核对必填字段与取值范围。"
    except Exception:  # noqa: BLE001 - never leak internal tracebacks to model or API
        err_msg = "数据查询异常，请核实数据或稍后重试。"

    return {
        "call_id": cid,
        "iteration": iteration,
        "agent": agent_name,
        "evidence_id": None,
        "deduplicated": False,
        "tool": tool_name,
        "query": safe_args,
        "elapsed_ms": round((time.monotonic() - started) * 1000, 3),
        "result": {
            "ok": False,
            "tool": tool_name,
            "error": err_msg,
        },
    }
