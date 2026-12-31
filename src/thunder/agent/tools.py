"""Seven request-bound Python tools. No model-provided session, path or version."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from thunder.application.evidence import (
    check_forecast,
    check_observations,
    check_ranking,
    checked,
    regulation_refs,
    render,
    require,
    sources,
)
from thunder.application.reports import prepare_report
from thunder.config import TIME_MAX_EXCLUSIVE, TIME_ORIGIN
from thunder.exceptions import ThunderError, ToolInputError
from thunder.grid_utils import forecast_window, parse_event_time

from .state import Queries


class Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Observation(Arguments):
    start_time: str
    end_time: str | None = None
    line_id: str | None = None
    top_n: int = Field(default=10, ge=1, le=100)


class Prediction(Arguments):
    time: str
    product: Literal["near", "h1x24", "h3x8"] = "near"
    head: int = 1


class Grid(Prediction):
    line_id: str | None = None
    cell_id: int | None = Field(default=None, ge=0, le=4614)
    top_n: int = Field(default=10, ge=1, le=100)


class Line(Prediction):
    line_id: str


class Ranking(Prediction):
    top_n: int = Field(default=5, ge=1, le=10)


class Measures(Arguments):
    query: str | None = Field(default=None, max_length=200)
    line_id: str | None = None
    risk_level: Literal["red", "orange", "yellow", "blue"] | None = None
    top_k: int = Field(default=5, ge=1, le=18)


@dataclass(frozen=True)
class Spec:
    role: str
    args: type[Arguments]
    description: str

    def definition(self, name: str) -> dict:
        return {
            "type": "function",
            "function": {
                "name": name,
                "description": self.description,
                "parameters": self.args.model_json_schema(),
            },
        }


TOOLS = {
    "get_data_capabilities": Spec(
        "supervisor", Arguments, "核实可用产品、时段与能力边界"
    ),
    "query_lightning": Spec(
        "obs", Observation, "同一精确左闭右开时间窗的全域或走廊实况"
    ),
    "query_grid_probability": Spec("risk", Grid, "已发布的全域、走廊或单格概率与热点"),
    "assess_line_risk": Spec("risk", Line, "单线风险分、等级、暴露与依据"),
    "rank_risk_lines": Spec("risk", Ranking, "重点线路排行与全部线路的等级分布"),
    "search_measures": Spec("report", Measures, "措施与原始出处"),
    "build_report": Spec("report", Ranking, "准备全域五段式报告，仅限明确生成请求"),
}


def normalize(name: str, args: dict) -> dict:
    if name not in TOOLS:
        raise ToolInputError("未知工具，拒绝执行。")
    try:
        parsed = TOOLS[name].args.model_validate(args)
    except ValidationError as exc:
        field = str(exc.errors()[0]["loc"][0]) if exc.errors()[0]["loc"] else ""
        hint = {
            "cell_id": "格点编号应为 0 至 4614 的整数",
            "top_k": "措施条数为 1 至 18",
            "top_n": "排名或报告条数为 1 至 10，热点条数为 1 至 100",
            "product": "产品必须为 near、h1x24 或 h3x8",
            "line_id": "请提供有效线路编号",
            "risk_level": "等级必须为 red、orange、yellow 或 blue",
        }.get(field, "请核对必填字段、类型和合法范围")
        raise ToolInputError(f"工具参数无效，{hint}。") from exc
    p = parsed.model_dump(exclude_none=True)
    if "line_id" in p and p["line_id"] not in {f"FDR-{i:02d}" for i in range(1, 11)}:
        raise ToolInputError("线路编号应为 FDR-01 至 FDR-10。")
    if isinstance(parsed, Prediction):
        if "product" in args and "head" not in args and p["product"] != "near":
            raise ToolInputError("请为所选分段产品指定预报头。")
        p["time"] = forecast_window(p["time"], p["product"], p["head"])[
            "requested_time"
        ]
    if isinstance(parsed, Observation):
        start = parse_event_time(p["start_time"])
        end = (
            parse_event_time(p["end_time"])
            if "end_time" in p
            else start + timedelta(hours=1)
        )
        if (
            not TIME_ORIGIN <= start < end <= TIME_MAX_EXCLUSIVE
            or end - start > timedelta(hours=24)
        ):
            raise ToolInputError(
                "实况窗口须在 2026 年 6 月内，开始早于结束，最长 24 小时。"
            )
        for key, value in (("start_time", start), ("end_time", end)):
            p[key] = value.isoformat(
                timespec="milliseconds" if value.microsecond else "seconds"
            )
    return p


@dataclass
class Execution:
    result: dict
    draft: dict | None = None
    facts: dict = field(default_factory=dict)


def execute(
    q: Queries, name: str, args: dict, trace_id: str, call_id: str
) -> Execution:
    p = normalize(name, args)
    draft, facts = None, {}
    caveats = ["2 km 教学样本，不作生产调度或单塔定位。"]
    if name == "get_data_capabilities":
        data = checked(q, "getCapabilities")
        if data["registered_products"]:
            # Keep ranges, never the tower catalogue or coordinates returned by the directory.
            from thunder.config import FRAME_SECONDS

            by_product = {}
            for entry in checked(q, "getMeta")["products"]:
                by_product.setdefault(entry["product"], []).extend(entry["frame_ids"])
            ranges = {}
            for product, indices in by_product.items():
                periods = []
                for index in sorted(set(indices)):
                    if not periods or index != periods[-1][1] + 1:
                        periods.append([index, index])
                    else:
                        periods[-1][1] = index
                ranges[product] = [
                    [
                        (
                            TIME_ORIGIN + timedelta(seconds=idx * FRAME_SECONDS)
                        ).isoformat()
                        for idx in pair
                    ]
                    for pair in periods
                ]
            data = {**data, "available_forecasts": ranges}
    elif name == "query_lightning":
        row = checked(
            q,
            "getObservations",
            start=p["start_time"],
            end=p["end_time"],
            points=0,
            **({"line_id": p["line_id"]} if "line_id" in p else {}),
        )
        check_observations(row, p["start_time"], p["end_time"], p.get("line_id"))
        data = {
            k: row[k]
            for k in ("total_strokes", "active_cells", "positive", "negative", "frames")
        }
        data["max_current_ka"] = row["max_abs_ka"]
        data["hotspots"] = sorted(
            row["cells"], key=lambda x: (-x["count"], x["cell_id"])
        )[: p["top_n"]]
        caveats.append("按事件毫秒筛选入格实况，走廊按唯一格去重。")
    elif name == "query_grid_probability":
        data = checked(q, "getGridStats", **p)
        win = check_forecast(data, p)
        data = {**data, **win}
        caveats.append("校准后未平滑，窗口间概率不能累加。")
    elif name == "assess_line_risk":
        detail = checked(q, "getLineDetail", **p)
        win = check_forecast(detail, p)
        require(
            detail["risk"]["line_id"] == p["line_id"], "单线风险证据与目标线路不一致。"
        )
        data = {
            **detail["risk"],
            **win,
            "model_version": detail["model_version"],
            "voltage_factor": detail["voltage_factor"],
            "history_factor": detail["history_factor"],
            "contributions": detail.get("contributions", []),
            "verdict": "按逐塔概率均值乘电压和静态历史系数，以未舍入原分定级。",
        }
        caveats.append("风险分只作走廊排序，不是跳闸概率。")
    elif name == "rank_risk_lines":
        data = checked(q, "getLines", **{k: v for k, v in p.items() if k != "top_n"})
        win = check_forecast(data, p)
        check_ranking(data)
        data = {**data, **win, "rank": data["rank"][: p["top_n"]]}
        caveats.append("分布按全榜统计。同分按线路号升序。")
    elif name == "search_measures":
        data = checked(q, "findMeasures", **p)
        require(
            all(x["measure_id"] != "M006" and x.get("citation") for x in data["items"]),
            "措施电压或出处不符合要求。",
        )
        facts = regulation_refs(q, data["items"])
        if p.get("risk_level"):
            caveats.append("等级映射属于项目研判规则，不代表规程直接规定。")
    else:
        draft, facts = prepare_report(q, p, trace_id, call_id)
        data = {k: draft[k] for k in ("report_id", "markdown", "evidence")}
        data["top_line"] = (facts.get("E4", {}).get("data", {}).get("rank") or [{}])[
            0
        ].get("line_id")
    result = {
        "ok": True,
        "tool": name,
        "query": p,
        "data": data,
        "sources": sources(q, name, p),
        "caveats": caveats,
        "summary": render(name, data, p)[:1200],
    }
    return Execution(result, draft, facts)


def call_tool(q: Queries, name: str, **args) -> dict:
    """Direct tools never persist a report. Unknown names cannot reach a query."""
    try:
        return execute(q, name, args, uuid4().hex, uuid4().hex).result
    except ThunderError as exc:
        return {"ok": False, "tool": name, "error": exc.message}
    except Exception:  # noqa: BLE001 - do not send library failures into the model context
        return {
            "ok": False,
            "tool": name,
            "error": "数据查询异常，请核实数据或稍后重试。",
        }


def get_data_capabilities(q):
    return call_tool(q, "get_data_capabilities")


def query_lightning(q, start_time, end_time=None, line_id=None, top_n=10):
    return call_tool(
        q,
        "query_lightning",
        start_time=start_time,
        end_time=end_time,
        line_id=line_id,
        top_n=top_n,
    )


def query_grid_probability(
    q, time, product="near", head=1, line_id=None, cell_id=None, top_n=10
):
    return call_tool(
        q,
        "query_grid_probability",
        time=time,
        product=product,
        head=head,
        line_id=line_id,
        cell_id=cell_id,
        top_n=top_n,
    )


def assess_line_risk(q, time, line_id, product="near", head=1):
    return call_tool(
        q, "assess_line_risk", time=time, product=product, head=head, line_id=line_id
    )


def rank_risk_lines(q, time, product="near", head=1, top_n=5):
    return call_tool(
        q, "rank_risk_lines", time=time, product=product, head=head, top_n=top_n
    )


def search_measures(q, query=None, line_id=None, risk_level=None, top_k=5):
    return call_tool(
        q,
        "search_measures",
        query=query,
        line_id=line_id,
        risk_level=risk_level,
        top_k=top_k,
    )


def build_report(q, time, product="near", head=1, top_n=5):
    return call_tool(
        q, "build_report", time=time, product=product, head=head, top_n=top_n
    )
