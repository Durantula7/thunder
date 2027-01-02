"""Prepare an immutable evidence-based report. Only the outer transaction may publish it."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
from uuid import uuid4

from thunder.config import TIME_ORIGIN
from thunder.grid_utils import forecast_window, parse_event_time

from .evidence import (
    LEVELS,
    NOTICE,
    ORIGIN_FIELDS,
    check_forecast,
    check_observations,
    check_ranking,
    checked,
    distribution_text,
    grid_text,
    measure_text,
    observation_text,
    previous_hour,
    public_record,
    regulation_refs,
    require,
    sources,
)

RULES_VERSION = "m6-v1"
TEMPLATE_VERSION = "five-v1"


def report_key(draft: dict) -> tuple:
    return tuple(
        draft[k]
        for k in (
            "version",
            "model_version",
            "frame_id",
            "product",
            "head",
            "top_n",
            "rules_version",
            "template_version",
        )
    )


REPORT_SECTIONS: tuple[tuple[str, str | None], ...] = (
    ("概况", "## 二、风险研判"),
    ("风险研判", "## 三、重点线路"),
    ("重点线路", "## 四、措施建议"),
    ("措施建议", "## 五、说明"),
    ("说明与溯源", None),
)


def _section_1_overview(meta: dict) -> str:
    return (
        "\n".join(
            [
                "# 雷电风险预警报告",
                "",
                "## 一、概况",
                "",
                (
                    f"起报 {meta['frame_time']}，有效时段 [{meta['valid_start']}, {meta['valid_end']})。"
                    f"数据版 {meta['version']}，模型版 {meta['model_version']}，产品 {meta['product']}，预报头 {meta['head']}。"
                    f"全域 65×71 格，使用校准后未平滑概率，校准方式 {meta['calibration']}，"
                    f"本头模型告警阈值 {meta['threshold']:g}。[E1]"
                ),
            ]
        )
        + "\n\n"
    )


def _section_2_assessment(meta: dict, obs: dict, grid: dict, lines: dict) -> str:
    window = previous_hour(meta)
    return (
        "\n".join(
            [
                "## 二、风险研判",
                "",
                observation_text(obs, window) + " [E2]",
                "",
                grid_text(grid, {}) + " [E3]",
                "",
                f"全线路等级分布为 {distribution_text(lines['level_distribution'])}。[E4]",
            ]
        )
        + "\n\n"
    )


def _section_3_key_lines(lines: dict, n: int) -> str:
    rows = [
        "## 三、重点线路",
        "",
        (
            "按逐塔概率均值 × 电压系数 × 历史系数计算，未舍入原分用于排序和定级。"
            "红、橙、黄的下界依次为 0.50、0.35、0.20，其他为蓝。格点概率达到 0.35 计入暴露。[E4]"
        ),
        "",
        "| 名次 | 线路 | 风险分 | 等级 | 暴露 / 总塔数 | 逐塔均值 | 电压系数 | 历史系数 |",
        "|---:|---|---:|---|---:|---:|---:|---:|",
    ]
    for i, r in enumerate(lines["rank"][:n], 1):
        rows.append(
            f"| {i} | {r['line_id']} | {r['risk_score']:.4f} | {LEVELS[r['risk_level']]} | "
            f"{r['exposed_towers']} / {r['tower_count']} | {r['tower_prob_mean']:.6f} | "
            f"{r['voltage_factor']:g} | {r['history_factor']:g} |"
        )
    return "\n".join(rows) + "\n\n"


def _section_4_measures(groups: dict) -> str:
    rows = ["## 四、措施建议", ""]
    for level, items in groups.items():
        rows.extend([f"**{LEVELS[level]}色** [E5]", ""])
        rows.extend(
            ["- " + measure_text(item) for item in items]
            if items
            else ["当前无该等级线路。"]
        )
        rows.append("")
    return "\n".join(rows) + "\n"


def _section_5_footer(meta: dict, evidence: list[dict]) -> str:
    rows = [
        "## 五、说明",
        "",
        NOTICE,
        (
            "风险分用于线路走廊排序，不代表跳闸概率。历史系数取静态台账。"
            "措施按本项目等级映射检索，规程索引用于核对原出处，不能据此安排作业。"
        ),
        "本头缺少校验标签，暂不可校验。[E1]"
        if not meta["has_labels"]
        else "校验结果不参与起报研判。[E1]",
        "",
        "证据与来源",
        "",
    ]
    for e in evidence:
        rows.append(f"- [{e['id']}] {e['tool']}，{e['source']}，{e['query_summary']}")
    return "\n".join(rows) + "\n"


def split_report_sections(markdown: str) -> list[tuple[str, str]]:
    chunks: list[tuple[str, str]] = []
    cursor = 0
    for title, next_heading in REPORT_SECTIONS:
        if next_heading is None:
            chunks.append((title, markdown[cursor:]))
        else:
            idx = markdown.find(next_heading, cursor)
            if idx == -1:
                chunks.append((title, markdown[cursor:]))
                cursor = len(markdown)
            else:
                chunks.append((title, markdown[cursor:idx]))
                cursor = idx
    return chunks


def _progress_meta(meta: dict, top_n: int) -> dict:
    return {
        "version": meta["version"],
        "model_version": meta["model_version"],
        "frame_id": meta["frame_id"],
        "frame_time": meta["frame_time"],
        "valid_start": meta.get("valid_start"),
        "valid_end": meta.get("valid_end"),
        "product": meta["product"],
        "head": meta["head"],
        "top_n": top_n,
    }


def _body(
    meta: dict,
    obs: dict,
    grid: dict,
    lines: dict,
    groups: dict,
    evidence: list[dict],
    n: int,
) -> str:
    return (
        _section_1_overview(meta)
        + _section_2_assessment(meta, obs, grid, lines)
        + _section_3_key_lines(lines, n)
        + _section_4_measures(groups)
        + _section_5_footer(meta, evidence)
    )


def prepare_report(
    q,
    params: dict,
    trace_id: str,
    call_id: str,
    *,
    on_progress: Callable[[dict], None] | None = None,
    on_chunk: Callable[[dict], None] | None = None,
) -> tuple[dict, dict]:
    cb = on_progress or on_chunk
    params = params.copy()
    n = params.pop("top_n")
    win = forecast_window(**params)
    day = win["frame_time"][:10]
    slot = {"product": params["product"], "head": params["head"]}
    availability = checked(q, "getAvailability", date=day, **slot)
    product = next(
        (
            p
            for p in availability["products"]
            if p["product"] == slot["product"]
            and p["date"] == day
            and win["frame_id"] in p["frame_ids"]
        ),
        None,
    )
    require(product is not None, "该起报帧或产品未发布预测，无法生成预警报告。")
    meta = {
        **win,
        "version": q.version,
        "model_version": product["model_version"],
        "top_n": n,
        "rules_version": RULES_VERSION,
        "template_version": TEMPLATE_VERSION,
    }
    if hasattr(q, "report_for_key"):
        cached = q.report_for_key(report_key(meta))
        if cached:
            restored = {
                "top_n": n,
                "rules_version": RULES_VERSION,
                "template_version": TEMPLATE_VERSION,
                **cached,
            }
            require(
                report_key(restored) == report_key(meta), "历史报告与本次请求不一致。"
            )
            if cb is not None:
                sections = split_report_sections(restored["markdown"])
                total = len(sections)
                for idx, (sec_name, delta) in enumerate(sections, 1):
                    evt = {
                        "section": sec_name,
                        "index": idx,
                        "total": total,
                        "delta": delta,
                    }
                    if idx == 1:
                        evt["meta"] = _progress_meta({**win, **restored}, n)
                    cb(evt)
            return restored, {"reused_trace_id": restored["trace_id"]}

    # The immutable body uses aligned times. Original user inputs belong to the current turn's trace.
    params = {"time": win["frame_time"], **slot}
    hour = previous_hour(params)
    require(
        parse_event_time(hour["start_time"]) >= TIME_ORIGIN,
        "起报前一小时实况覆盖不完整，无法生成正式报告。",
    )
    forecast = checked(q, "getForecast", **params)
    check_forecast(forecast, params, model=meta["model_version"])
    meta.update(
        time=params["time"],
        threshold=forecast["threshold"],
        has_labels=forecast.get("verification") is not None,
        calibration=forecast.get("calibration") or product["calibration"],
    )
    require(
        meta["threshold"] == product["thresholds"][slot["head"]],
        "报告预测阈值与同头清单不一致。",
    )
    section_1 = _section_1_overview(meta)
    if cb is not None:
        cb(
            {
                "section": "概况",
                "index": 1,
                "total": 5,
                "delta": section_1,
                "meta": _progress_meta(meta, n),
            }
        )

    obs = checked(
        q, "getObservations", start=hour["start_time"], end=hour["end_time"], points=0
    )
    check_observations(obs, hour["start_time"], hour["end_time"], None)
    grid = checked(q, "getGridStats", **params, top_n=10)
    lines = checked(q, "getLines", **params)
    for data in (grid, lines):
        check_forecast(data, params, model=meta["model_version"])
    require(
        grid["cell_count"] == 4615 and grid["threshold"] == meta["threshold"],
        "缺少同版全域格点证据。",
    )
    check_ranking(lines)
    section_2 = _section_2_assessment(meta, obs, grid, lines)
    if cb is not None:
        cb({"section": "风险研判", "index": 2, "total": 5, "delta": section_2})

    for risk in lines["rank"][:n]:
        if not {"voltage_factor", "history_factor"} <= risk.keys():
            detail = checked(q, "getLineDetail", **params, line_id=risk["line_id"])
            check_forecast(detail, params, model=meta["model_version"])
            require(
                detail["risk"]["line_id"] == risk["line_id"], "线路计算依据不匹配。"
            )
            risk.update(
                voltage_factor=detail["voltage_factor"],
                history_factor=detail["history_factor"],
            )
    section_3 = _section_3_key_lines(lines, n)
    if cb is not None:
        cb({"section": "重点线路", "index": 3, "total": 5, "delta": section_3})

    groups = {}
    for level in ("red", "orange", "yellow"):
        rows = []
        if lines["level_distribution"][level]:
            rows = checked(q, "findMeasures", risk_level=level, top_k=5)["items"]
            require(
                bool(rows)
                and all(r["measure_id"] != "M006" and r.get("citation") for r in rows),
                f"{LEVELS[level]}色等级缺少适用措施或出处，暂不生成报告。",
            )
        groups[level] = rows
    section_4 = _section_4_measures(groups)
    if cb is not None:
        cb({"section": "措施建议", "index": 4, "total": 5, "delta": section_4})

    evidence = []
    facts = {}

    def bind(key, tool, query, result, summary):
        refs = ["manifest.json"] if key == "E1" else sources(q, tool, query)
        evidence.append(
            public_record(
                key,
                call_id,
                trace_id,
                q.version,
                tool,
                query,
                refs,
                summary,
                meta["model_version"],
            )
        )
        facts[key] = {"query": query, "data": result, "sources": refs}

    bind(
        "E1",
        "get_data_capabilities",
        params,
        meta,
        f"{day}，{meta['model_version']}，阈值 {meta['threshold']:g}",
    )
    bind("E2", "query_lightning", hour, obs, observation_text(obs, hour))
    bind(
        "E3",
        "query_grid_probability",
        {**params, "top_n": 10},
        grid,
        grid_text(grid, {}),
    )
    bind(
        "E4",
        "rank_risk_lines",
        {**params, "top_n": 10},
        lines,
        distribution_text(lines["level_distribution"]),
    )
    bind(
        "E5",
        "search_measures",
        {"risk_level": ",".join(k for k, v in groups.items() if v) or "无", "top_k": 5},
        groups,
        "，".join(
            LEVELS[k]
            + "色 "
            + ("、".join(r["measure_id"] for r in v) or "无该等级线路")
            for k, v in groups.items()
        ),
    )
    evidence[-1].update(
        regulation_refs(q, (row for items in groups.values() for row in items))
    )
    section_5 = _section_5_footer(meta, evidence)
    body = section_1 + section_2 + section_3 + section_4 + section_5
    require(
        len(evidence) == 5 and all(f"[{e['id']}]" in body for e in evidence),
        "报告证据引用不完整。",
    )
    if cb is not None:
        cb({"section": "说明与溯源", "index": 5, "total": 5, "delta": section_5})
    draft = {
        k: meta[k]
        for k in (
            *ORIGIN_FIELDS,
            "version",
            "top_n",
            "rules_version",
            "template_version",
        )
    }
    draft.update(
        request_id=trace_id,
        trace_id=trace_id,
        report_id=uuid4().hex,
        created_at=datetime.now(timezone.utc).isoformat(),
        markdown=body,
        evidence=evidence,
    )
    return draft, facts
