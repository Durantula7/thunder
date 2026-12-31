"""Evidence is joined by scope, query and field, never by matching free text."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

from thunder.config import NON_PRODUCTION_NOTICE, SAMPLE_STATEMENT
from thunder.exceptions import DataNotReadyError
from thunder.grid_utils import forecast_window, parse_event_time

LEVELS = {"red": "红", "orange": "橙", "yellow": "黄", "blue": "蓝"}
NOTICE = f"{SAMPLE_STATEMENT}。{NON_PRODUCTION_NOTICE}"
ORIGIN_FIELDS = ("frame_time", "frame_id", "product", "head", "model_version")
LABELS = {
    "query_lightning": "实况落雷",
    "query_grid_probability": "格点概率",
    "assess_line_risk": "单线风险",
    "rank_risk_lines": "线路排行",
    "get_data_capabilities": "能力核验",
    "search_measures": "措施检索",
    "build_report": "预警报告",
}


def require(ok: bool, reason: str) -> None:
    if not ok:
        raise DataNotReadyError(reason)


def checked(q, operation: str, **params: Any) -> dict:
    result = q.call(operation, **params)
    require(result.get("version") == q.version, "查询结果与本次数据版本不一致。")
    return result


def check_forecast(data: dict, params: dict, *, model: str | None = None) -> dict:
    window = forecast_window(params["time"], params["product"], params["head"])
    require(
        all(data.get(k) == window[k] for k in ORIGIN_FIELDS[:-1]),
        "预测证据与目标起报帧或产品不一致。",
    )
    require(
        bool(data.get("model_version"))
        and (not model or model == data["model_version"]),
        "预测模型版本不一致。",
    )
    for k in ("valid_start", "valid_end"):
        if k in data:
            require(data[k] == window[k], "预测有效窗与产品不一致。")
    return window


def check_observations(data: dict, start: str, end: str, line_id: str | None) -> None:
    require(
        data.get("line_id") == line_id
        and parse_event_time(data["start"]) == parse_event_time(start)
        and parse_event_time(data["end"]) == parse_event_time(end),
        "实况证据的时间或线路范围不符。",
    )
    require(
        data["positive"] + data["negative"] + data.get("zero", 0)
        == data["total_strokes"]
        and sum(f["total_strokes"] for f in data["frames"]) == data["total_strokes"],
        "实况分帧、极性和总次数未能对账。",
    )


def check_ranking(lines: dict) -> None:
    rank = lines["rank"]
    distribution = lines["level_distribution"]
    require(
        len(rank) == 10
        and {x["line_id"] for x in rank} == {f"FDR-{i:02d}" for i in range(1, 11)},
        "缺少完整的在运线路全榜。",
    )
    require(
        sum(distribution.values()) == 10
        and all(
            distribution.get(k) == sum(x["risk_level"] == k for x in rank)
            for k in LEVELS
        ),
        "全榜与风险等级分布不一致。",
    )


def regulation_refs(q, rows) -> dict:
    """Keep only verifiable historical index titles and codes, never invented clauses."""
    ids = sorted({key for row in rows for key in row["reg_ids"]})
    refs = []
    for key in ids:
        item = checked(q, "getRegulation", reg_id=key)
        require(item["reg_id"] == key, "规程索引与措施出处不符。")
        refs.append({k: item[k] for k in ("reg_id", "title", "code")})
    return {"reg_ids": ids, "regulations": refs}


def previous_hour(params: dict) -> dict:
    frame = forecast_window(params["time"], params["product"], params["head"])[
        "frame_time"
    ]
    return {
        "start_time": (parse_event_time(frame) - timedelta(hours=1)).isoformat(),
        "end_time": frame,
    }


def sources(q, tool: str, params: dict) -> list[str]:
    csv = getattr(q, "mode", None) == "csv" or q.version.startswith("csv-")

    def table(name):
        return f"{name}.csv" if csv else f"tables/{name}.parquet"

    if tool == "query_lightning":
        start, end = map(parse_event_time, (params["start_time"], params["end_time"]))
        paths = (
            ["lightning_points_202606.csv"]
            if csv
            else [
                f"events/date={day.isoformat()}/part-*.parquet"
                for day in dict.fromkeys(
                    (start.date(), (end - timedelta(microseconds=1)).date())
                )
            ]
        )
        return paths + ([table("towers")] if params.get("line_id") else [])
    if tool == "search_measures":
        return [table("measures_library"), table("regulations_index")]
    if tool == "get_data_capabilities":
        return ["results/data_quality.json" if csv else "manifest.json"]
    paths = [
        "manifest.json",
        f"predictions/{params['product']}/{params['time'][:10]}.npy",
    ]
    if params.get("line_id") or tool in ("rank_risk_lines", "build_report"):
        paths.extend([table("lines"), table("towers")])
    return paths


def conditions(params: dict) -> str:
    return (
        "，".join(f"{k}={v}" for k, v in params.items() if v is not None)[:600]
        or "当前发布与查询能力"
    )


def public_record(
    eid: str,
    call_id: str,
    trace_id: str,
    version: str,
    tool: str,
    params: dict,
    paths: list[str],
    summary: str,
    model: str | None = None,
) -> dict:
    return {
        "id": eid,
        "tool": tool,
        "source": "、".join(paths),
        "query_summary": conditions(params),
        "version": version,
        "trace_id": trace_id,
        "call_id": call_id,
        "model_version": model,
        "result_summary": summary[:1200],
    }


def distribution_text(data: dict) -> str:
    return "、".join(f"{name} {data[k]} 条" for k, name in LEVELS.items())


def line_text(risk: dict) -> str:
    return (
        f"{risk['line_id']} 风险分 {risk['risk_score']:.4f}，{LEVELS[risk['risk_level']]}色，"
        f"暴露 {risk['exposed_towers']}/{risk['tower_count']} 基。"
    )


def measure_text(item: dict) -> str:
    ref = "、".join(item["reg_ids"])
    index = f"，相关索引 {ref}" if ref else "，无可核实的对应规程索引"
    return (
        f"{item['measure_id']}（{item['category']}，优先级 {item['priority']}，{item['applicable_voltage']}）"
        f"{item['measure_text']} 来源为{item.get('source_type', '原始措施库')}，{item['citation']}{index}。"
    )


def observation_text(data: dict, params: dict) -> str:
    area = f"{params['line_id']} 走廊" if params.get("line_id") else "全域"
    peak = data.get("max_current_ka", data.get("max_abs_ka"))
    peak_text = f"最大绝对电流 {peak:g} kA" if peak is not None else "无落雷，峰值为空"
    return (
        f"{area}实况 [{params['start_time']}, {params['end_time']}) "
        f"落雷 {data['total_strokes']:,} 次，活跃 {data['active_cells']} 格，正闪 {data['positive']} 次，"
        f"负闪 {data['negative']} 次，{peak_text}。"
    )


def grid_text(data: dict, params: dict) -> str:
    area = f"{params['line_id']} 走廊" if params.get("line_id") else "全域"
    if params.get("cell_id") is not None:
        area += f"格点 {params['cell_id']}"
    if not data["cell_count"]:
        return f"{area}没有符合条件的格点。"
    hot = "、".join(
        f"{x['cell_id']}（{x['probability']:.4%}）" for x in data["top_cells"]
    )
    return (
        f"{area}共 {data['cell_count']} 格，概率均值 {data['prob_mean']:.4%}，峰值 {data['prob_max']:.4%}。"
        f"达到模型阈值 {data['threshold']:g} 的有 {data['cells_ge_threshold']} 格，"
        f"达到暴露阈值 0.35 的有 {data['cells_ge_expose']} 格。热点为 {hot}。"
    )


def render(
    tool: str,
    data: dict,
    params: dict,
    *,
    focus: str | None = None,
    explain: bool = False,
) -> str:
    if tool == "query_lightning":
        return observation_text(data, params)
    if tool == "query_grid_probability":
        return grid_text(data, params)
    if tool == "assess_line_risk":
        result = (
            line_text(data) + f"逐塔概率均值 {data['tower_prob_mean']:.6f} × "
            f"电压系数 {data['voltage_factor']:g} × 台账历史系数 {data['history_factor']:g}，"
            "按未舍入原分定级。格点概率达到 0.35 的杆塔计入暴露。"
        )
        if explain and data.get("contributions"):
            result += (
                "\n各格对逐塔均值的贡献为 "
                + "、".join(
                    f"{x['cell_id']} 格（{x['tower_count']} 基，{x['contribution']:.6f}）"
                    for x in data["contributions"]
                )
                + "。"
            )
        return result
    if tool == "rank_risk_lines":
        rank = data["rank"]
        rows = [f"第 {i} 名 " + line_text(row) for i, row in enumerate(rank, 1)]
        if focus:
            place = next(
                (i for i, row in enumerate(rank, 1) if row["line_id"] == focus), None
            )
            require(place is not None, "全榜缺少所查询的线路。")
            rows.insert(0, f"{focus} 在全部线路中排第 {place} 名。")
        return (
            "全榜分布为 "
            + distribution_text(data["level_distribution"])
            + "。按未舍入原分排序。\n"
            + "\n".join(rows)
        )
    if tool == "search_measures":
        return (
            "\n".join(map(measure_text, data["items"]))
            or "措施库没有匹配结果，未补写条文。"
        )
    if tool == "get_data_capabilities":
        products = "、".join(data["registered_products"]) or "无可用预测产品"
        windows = [
            f"{key} 可用起报帧 "
            + "、".join(
                left if left == right else left + " 至 " + right
                for left, right in spans
            )
            for key, spans in data.get("available_forecasts", {}).items()
        ]
        return (
            f"实况范围 [{data['observation_start']}, {data['observation_end']})，"
            f"单次最长 {data['max_observation_hours']} 小时。已发布产品为 {products}。"
            + ("。".join(windows) + "。" if windows else "")
            + f"支持 {'、'.join(data['supported'])}，不支持 {'、'.join(data['unsupported'])}。"
            f"规划模式为 {data['planner']}。"
        )
    return "已准备覆盖全域及重点线路的五段报告。"
