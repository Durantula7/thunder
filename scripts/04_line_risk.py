# ruff: noqa: N999  -- required assignment filename
"""Independent operator entry point for M4 line risk sensitivity analysis and one-page brief."""

from __future__ import annotations

import argparse
import os
import sys
from contextlib import closing
from datetime import timedelta
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "src"))

from server.settings import configure
from thunder.application.queries import Queries
from thunder.config import SAMPLE_STATEMENT, TIME_ORIGIN
from thunder.exceptions import DataNotReadyError, ThunderError
from thunder.grid_utils import forecast_window, parse_event_time, rc_from_cell_id

DEFAULT_COMPARE_TIME = "2026-06-28T12:45:00"
PRIORITY_GUIDANCE = "线路走廊风险排序较高，建议优先巡检 / 值守"
LEVELS = {"red": "红", "orange": "橙", "yellow": "黄", "blue": "蓝"}
SCENARIO_LABELS = (
    ("S1", "基准配置"),
    ("S2", "Top-10 均值聚合"),
    ("S3", "暴露阈值下调至 0.20"),
    ("S4", "暴露阈值上调至 0.50"),
    ("S5", "关闭静态历史系数"),
    ("S6", "严重度乘子 ×0.8"),
    ("S7", "严重度乘子 ×1.2"),
)


def split_attribution(frame_id: int) -> dict[str, str]:
    """Map a 15-min global frame index to its official M3 temporal split attribution."""
    if 0 <= frame_id <= 1910:
        return {
            "code": "train",
            "label": "教学演示帧（train 段）",
            "range_text": "帧 0..1910（2026-06-01T00:00:00 ~ 2026-06-20T21:30:00）",
            "note": (
                "该时刻位于模型训练期样本内，仅用于教学演示、态势交互与风险公式复算核对，"
                "不得用于证明模型在未见样本上的泛化性能；客观泛化表现请对照独立测试段（test 段）。"
            ),
        }
    if 2006 <= frame_id <= 2339:
        return {
            "code": "val",
            "label": "验证校准段（val 段）",
            "range_text": "帧 2006..2339（2026-06-21T21:30:00 ~ 2026-06-25T08:45:00）",
            "note": "该时刻位于验证期，已参与早停监控、概率校准器拟合与CSI最优告警阈值选取。",
        }
    if 2435 <= frame_id <= 2783:
        return {
            "code": "test",
            "label": "独立测试段（test 段）",
            "range_text": "帧 2435..2783（2026-06-26T08:45:00 ~ 2026-06-29T23:45:00）",
            "note": "该时刻位于严格冻结的独立测试期，全程未参与训练、调参、选阈值或校准拟合，代表样本外客观评估口径。",
        }
    if 1911 <= frame_id <= 2005 or 2340 <= frame_id <= 2434:
        return {
            "code": "purged",
            "label": "防泄漏隔离缓冲段（purged 段）",
            "range_text": "帧 1911..2005 / 2340..2434",
            "note": "该时刻位于跨切分 24 小时未来标签防泄漏缓冲带，不计入训练、验证或测试指标统计。",
        }
    return {
        "code": "tail",
        "label": "全月末尾不足 24h 标签覆盖段",
        "range_text": "帧 2784..2879",
        "note": "该时刻距全月数据截止不足 24 小时。",
    }


def _checked_call(q: Queries, operation: str, **params) -> dict:
    result = q.call(operation, **params)
    if result.get("version") != q.version:
        raise DataNotReadyError("快照版本不一致，已中止生成报告。")
    return result


def _query_pre_hour_observations(
    q: Queries,
    frame_time: str,
    line_ids: list[str] | None = None,
) -> dict:
    end_dt = parse_event_time(frame_time)
    start_dt = max(TIME_ORIGIN, end_dt - timedelta(hours=1))
    if start_dt >= end_dt:
        return {
            "available": False,
            "start": frame_time,
            "end": frame_time,
            "partial": True,
            "domain": None,
            "by_line": {},
            "reason": "起报时刻位于数据集起始边界，无起报前实况窗口。",
        }
    start_iso = start_dt.isoformat()
    end_iso = end_dt.isoformat()
    partial = (end_dt - start_dt) < timedelta(hours=1)
    try:
        domain = _checked_call(q, "getObservations", start=start_iso, end=end_iso, points=0)
        by_line = {}
        for lid in line_ids or []:
            by_line[lid] = _checked_call(
                q,
                "getObservations",
                start=start_iso,
                end=end_iso,
                line_id=lid,
                points=0,
            )
        return {
            "available": True,
            "start": domain["start"],
            "end": domain["end"],
            "partial": partial,
            "domain": domain,
            "by_line": by_line,
            "reason": None,
        }
    except DataNotReadyError as exc:
        return {
            "available": False,
            "start": start_iso,
            "end": end_iso,
            "partial": partial,
            "domain": None,
            "by_line": {},
            "reason": exc.message,
        }


def collect_snapshot_bundle(
    q: Queries,
    *,
    time: str,
    product: str,
    head: int,
    compare_time: str | None = DEFAULT_COMPARE_TIME,
    no_compare: bool = False,
    compare_explicit: bool = False,
) -> dict:
    """Read all primary and comparison M4 facts atomically from one pinned Queries snapshot."""
    req_params = {"time": time, "product": product, "head": head}
    forecast = _checked_call(q, "getForecast", **req_params)
    aligned_params = {"time": forecast["frame_time"], "product": product, "head": head}
    ranking = _checked_call(q, "getLines", **req_params)
    sensitivity = _checked_call(q, "getSensitivity", **req_params)
    grid_stats = _checked_call(q, "getGridStats", **aligned_params, top_n=5)
    primary_split = split_attribution(forecast["frame_id"])

    dist = ranking["level_distribution"]
    focus_count = min(len(ranking["rank"]), max(5, dist["red"] + dist["orange"]))
    focus_lines = [row["line_id"] for row in ranking["rank"][:focus_count]]

    line_details = {
        lid: _checked_call(q, "getLineDetail", **aligned_params, line_id=lid) for lid in focus_lines
    }
    obs_bundle = _query_pre_hour_observations(q, forecast["frame_time"], focus_lines)

    measures_by_level: dict[str, list[dict]] = {}
    regulations: dict[str, dict] = {}
    for level in ("red", "orange", "yellow", "blue"):
        raw_items = _checked_call(q, "findMeasures", risk_level=level, top_k=5)["items"]
        filtered = [item for item in raw_items if item["measure_id"] != "M006"]
        for item in filtered:
            for reg_id in item.get("reg_ids") or []:
                if reg_id not in regulations:
                    regulations[reg_id] = _checked_call(q, "getRegulation", reg_id=reg_id)
        measures_by_level[level] = filtered

    if no_compare or not compare_time:
        compare = {
            "status": "disabled",
            "reason": "已通过 `--no-compare` 显式关闭独立测试段（test 段）对照查询。",
        }
    else:
        cmp_window = forecast_window(compare_time, product, head)
        cmp_split = split_attribution(cmp_window["frame_id"])
        if cmp_window["frame_id"] == forecast["frame_id"]:
            compare = {
                "status": "same_frame",
                "requested_time": cmp_window["requested_time"],
                "frame_time": cmp_window["frame_time"],
                "frame_id": cmp_window["frame_id"],
                "split": cmp_split,
                "reason": "主起报帧与对照起报帧相同，已直接作为主评估帧展示。",
            }
        elif primary_split["code"] == "test" and not compare_explicit:
            compare = {
                "status": "primary_is_test",
                "requested_time": cmp_window["requested_time"],
                "frame_time": cmp_window["frame_time"],
                "frame_id": cmp_window["frame_id"],
                "split": cmp_split,
                "reason": "当前主起报帧已位于独立测试段（test 段），无需额外叠加默认测试段对照。",
            }
        else:
            cmp_params = {"time": compare_time, "product": product, "head": head}
            try:
                cmp_forecast = _checked_call(q, "getForecast", **cmp_params)
                cmp_ranking = _checked_call(q, "getLines", **cmp_params)
                cmp_sensitivity = _checked_call(q, "getSensitivity", **cmp_params)
                cmp_obs = _query_pre_hour_observations(q, cmp_forecast["frame_time"])
                compare = {
                    "status": "ready",
                    "requested_time": cmp_forecast["requested_time"],
                    "frame_time": cmp_forecast["frame_time"],
                    "frame_id": cmp_forecast["frame_id"],
                    "split": split_attribution(cmp_forecast["frame_id"]),
                    "forecast": cmp_forecast,
                    "ranking": cmp_ranking,
                    "sensitivity": cmp_sensitivity,
                    "observations": cmp_obs,
                    "reason": None,
                }
            except DataNotReadyError as exc:
                compare = {
                    "status": "unavailable",
                    "requested_time": cmp_window["requested_time"],
                    "frame_time": cmp_window["frame_time"],
                    "frame_id": cmp_window["frame_id"],
                    "split": cmp_split,
                    "reason": f"当前数据包未包含对照帧 {cmp_window['frame_time']}（帧 {cmp_window['frame_id']}）的同产品预测：{exc.message}",
                }

    return {
        "version": q.version,
        "mode": q.mode,
        "forecast": forecast,
        "ranking": ranking,
        "sensitivity": sensitivity,
        "grid_stats": grid_stats,
        "split": primary_split,
        "focus_lines": focus_lines,
        "line_details": line_details,
        "observations": obs_bundle,
        "measures_by_level": measures_by_level,
        "regulations": regulations,
        "compare": compare,
    }


def _distribution_summary(dist: dict[str, int]) -> str:
    return "、".join(f"{name} {dist[key]} 条" for key, name in LEVELS.items())


def _corridor_guidance(risk_level: str, *, is_top_fallback: bool = False) -> str:
    if risk_level in ("red", "orange") or is_top_fallback:
        return PRIORITY_GUIDANCE
    if risk_level == "yellow":
        return "走廊风险排序次高（黄色关注），建议结合巡视计划加强走廊跟踪"
    return "走廊风险处于常态区间，保持常规巡视与台账监测"


def _format_hit_rate(value: float | None) -> str:
    return "不可计算" if value is None else f"{value:.2%}"


def _format_top_contributions(detail: dict, limit: int = 3) -> str:
    items = sorted(
        detail["contributions"],
        key=lambda c: (-c["contribution"], -c["probability"], c["cell_id"]),
    )[:limit]
    parts = []
    for item in items:
        row, col = rc_from_cell_id(item["cell_id"])
        parts.append(
            f"格 {item['cell_id']}（r{row},c{col}；p={item['probability']:.4f}，"
            f"{item['tower_count']} 基，均值贡献 {item['contribution']:.4f}）"
        )
    return "；".join(parts) if parts else "无走廊格点映射"


def _format_obs_cell(obs_item: dict | None) -> str:
    if obs_item is None:
        return "实况暂缺"
    strokes = obs_item["total_strokes"]
    active = obs_item["active_cells"]
    peak = obs_item.get("max_abs_ka")
    if strokes == 0 or peak is None:
        return "0 次 / 0 格"
    return f"{strokes:,} 次 / {active} 格（峰值 {peak:g} kA）"


def _boundary_lines() -> list[str]:
    return [
        (
            "1. **2 km 网格空间分辨率边界**：预测概率与实况聚合均基于 `2 km × 2 km` 规则网格（65×71 共 4,615 格），"
            "仅反映线路走廊网格尺度的雷电活动概率，**无法定位单基杆塔雷击位置**（严禁作逐塔雷击点定位推断）；"
            "`exposed_towers`（格点概率 ≥ 0.35）**仅用于巡检人力与运维资源投放规模估计**。"
        ),
        (
            "2. **走廊风险分物理含义边界**：线路走廊 `risk_score` 仅用于多线路走廊相对风险排序与“"
            f"{PRIORITY_GUIDANCE}”资源优先级调配，**不等于线路跳闸概率**（乘积加权后分值可大于 1，"
            "不得解释为故障发生率，亦不得作为带电作业许可或排班依据）。"
        ),
        (
            "3. **静态历史故障系数边界**：历史易雷击系数（`history_factor = 1 + min(historical_fault_count, 5) × 0.04`）"
            "**仅作静态台账经验加权**，不代表起报时刻实时设备绝缘缺陷或当月已发故障次数。"
        ),
    ]


def render_sensitivity(data: dict, forecast: dict, ranking: dict, mode: str, *, compare: dict | None = None) -> str:
    """Render results/line_risk_sensitivity.md from a consistent snapshot."""
    split = split_attribution(data["frame_id"])
    dist = ranking["level_distribution"]
    has_red_orange = (dist["red"] + dist["orange"]) > 0
    total_exposed = sum(r["exposed_towers"] for r in ranking["rank"])
    total_towers = sum(r["tower_count"] for r in ranking["rank"])
    calibration = forecast.get("calibration") or "未标注"

    rows = [
        "# 线路雷电风险敏感性分析",
        "",
        f"{SAMPLE_STATEMENT}，仅供教学实训。",
        (
            "本次使用合成测试数据，仅验证程序行为。"
            if mode == "fixture"
            else "本次使用正式发布的校准后、未平滑概率（严禁将视觉平滑热力概率用于风险分计算与敏感性复算）。"
        ),
        "",
        (
            f"- **版本与模型溯源**：数据版 `{data['version']}`，模型 `{data['model_version']}`，"
            f"产品 `{data['product']}`，头 `{data['head']}`（校准方式：`{calibration}`）。"
        ),
        (
            f"- **对齐起报与有效窗**：请求时间 `{forecast['requested_time']}`，"
            f"对齐起报 `{data['frame_time']}`（帧 `{data['frame_id']}`），"
            f"有效窗 `[{forecast['valid_start']}, {forecast['valid_end']})`。"
        ),
        (
            f"- **时段切分归属**：主起报帧 `{data['frame_time']}`（帧 `{data['frame_id']}`）属于"
            f"**{split['label']}**（{split['range_text']}）。{split['note']}"
        ),
        (
            f"- **三类阈值区分**：同头格点告警阈值 `{forecast['threshold']:g}` 取自发布清单；"
            "杆塔暴露统计基准阈值 `0.35` 仅用于巡检人力与投放规模估计；"
            "线路风险等级阈值（红 `0.50` / 橙 `0.35` / 黄 `0.20`）按未舍入原分独立判定。"
        ),
        "",
        "## 一、基准排行（10 条在运线路全榜）",
        "",
        (
            "按全部杆塔所在 2 km 格点概率均值乘以电压系数、静态台账历史系数计算未舍入原分（`raw_risk_score`）。"
            "按未舍入原分降序，同分按线路号升序排列；红、橙、黄下界依次为 `0.50`、`0.35`、`0.20`，其余为蓝。"
            f"当前全榜分布为 **{_distribution_summary(dist)}**，暴露杆塔合计 **{total_exposed} / {total_towers}** 基。"
            f"对重点告警走廊统一采用合规处置口径：**{PRIORITY_GUIDANCE}**。"
        ),
        "",
        "| 名次 | 线路 | 风险分 | 等级 | 暴露数 / 总塔数 | 均值 | 电压系数 | 历史系数 | 走廊运维口径 |",
        "|---:|---|---:|---|---:|---:|---:|---:|---|",
    ]
    for idx, r in enumerate(ranking["rank"], 1):
        guidance = _corridor_guidance(r["risk_level"], is_top_fallback=(not has_red_orange and idx == 1))
        rows.append(
            f"| {idx} | {r['line_id']} | {r['risk_score']:.4f} | {LEVELS[r['risk_level']]} | "
            f"{r['exposed_towers']} / {r['tower_count']} | {r['tower_prob_mean']:.6f} | "
            f"{r['voltage_factor']:g} | {r['history_factor']:g} | {guidance} |"
        )

    rows.extend(
        [
            "",
            "## 二、七组单因素敏感性对照",
            "",
            "首行（S1）为官方基准配置；S2–S7 每次仅改变单一参数，暴露杆塔数始终按全线全部杆塔与对应暴露阈值统计。",
            "",
            "| 组别 | 对照说明 | 聚合方式 | 暴露阈值 | 历史系数 | 严重度 | 红线 | 橙线 | 红橙合计 | 暴露数 | 诊断命中率 |",
            "|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for (code, desc), item in zip(SCENARIO_LABELS, data["items"], strict=True):
        rate = _format_hit_rate(item["diagnostic_hit_rate"])
        method = "全塔均值" if item["aggregation"] == "mean" else "最高 10 基均值"
        red_orange = item["red"] + item["orange"]
        rows.append(
            f"| {code} | {desc} | {method} | {item['exposure_threshold']:.2f} | "
            f"{'开' if item['history_enabled'] else '关'} | {item['severity_multiplier']:.1f} | "
            f"{item['red']} | {item['orange']} | {red_orange} | {item['exposed_towers']} | {rate} |"
        )

    if len(data["items"]) == 7:
        s1, s2, s3, s4, s5, s6, s7 = data["items"]
        agg_change = (
            f"保持 `{s1['red']}/{s1['orange']}`（局部高值格点抬升了长走廊原分，但未跨过当前等级阈值）"
            if (s1["red"], s1["orange"]) == (s2["red"], s2["orange"])
            else f"由 `{s1['red']}/{s1['orange']}` 变为 `{s2['red']}/{s2['orange']}`（局部走廊高值格点放大了长线路均值）"
        )
        hist_change = (
            f"保持 `{s1['red']}/{s1['orange']}`"
            if (s1["red"], s1["orange"]) == (s5["red"], s5["orange"])
            else f"由 `{s1['red']}/{s1['orange']}` 变为 `{s5['red']}/{s5['orange']}`"
        )
        rows.extend(
            [
                "",
                "### 单因素变化解读",
                "",
                (
                    f"- **聚合方式（全塔均值 vs 最高 10 基均值）**：红/橙线路数{agg_change}，"
                    f"暴露塔数按全塔口径保持 `{s2['exposed_towers']}` 基不变。"
                ),
                (
                    f"- **暴露阈值（0.20 / 0.35 / 0.50）**：暴露杆塔规模由 `{s3['exposed_towers']}` 基 → "
                    f"`{s1['exposed_towers']}` 基 → `{s4['exposed_towers']}` 基单调收敛，用于衡量不同预警门槛下的巡检人力投放规模，不改变线路风险分与红/橙等级。"
                ),
                (
                    f"- **静态历史易雷击系数（开 vs 关）**：关闭台账历史系数后红/橙线路数{hist_change}。"
                ),
                (
                    f"- **严重度乘子（0.8 / 1.0 / 1.2）**：红/橙线路数依次为 `{s6['red']}/{s6['orange']}` → "
                    f"`{s1['red']}/{s1['orange']}` → `{s7['red']}/{s7['orange']}`，反映等级边界附近走廊对整体风险放大系数的敏感度。"
                ),
            ]
        )

    rows.extend(
        [
            "",
            (
                "诊断命中率按红、橙告警线路中有效窗内走廊至少一格出现入格实况落雷的线路占比计算；"
                "缺完整实况或无红橙告警时记为“不可计算”。该指标仅供事后教学复盘，严禁反哺起报推理或修正发布分数。"
            ),
        ]
    )

    rows.extend(["", "## 三、教学演示帧与独立测试段对照说明", ""])
    if compare and compare.get("status") == "ready":
        cf = compare["forecast"]
        cr = compare["ranking"]
        cs = compare["sensitivity"]
        cdist = cr["level_distribution"]
        c_exposed = sum(r["exposed_towers"] for r in cr["rank"])
        c_hit = _format_hit_rate(cs["items"][0]["diagnostic_hit_rate"])
        rows.extend(
            [
                (
                    f"为避免仅凭 **{split['label']}**（`{data['frame_time']}`，帧 `{data['frame_id']}`）高估外推表现，"
                    f"同快照自动对照 **{compare['split']['label']}**（起报 `{cf['frame_time']}`，帧 `{cf['frame_id']}`，"
                    f"有效窗 `[{cf['valid_start']}, {cf['valid_end']})`，同产品 `{cf['product']}` / 头 `{cf['head']}`）："
                ),
                "",
                (
                    f"- **测试段基准态势**：等级分布为 **{_distribution_summary(cdist)}**，"
                    f"暴露杆塔合计 **{c_exposed}** 基（格点概率 ≥ 0.35），基准红橙走廊有效窗诊断命中率 **{c_hit}**。"
                ),
                "",
                "| 测试段组别 | 聚合方式 | 暴露阈值 | 历史系数 | 严重度 | 红线 | 橙线 | 暴露数 | 诊断命中率 |",
                "|---|---|---:|---|---:|---:|---:|---:|---:|",
            ]
        )
        for (code, _), item in zip(SCENARIO_LABELS, cs["items"], strict=True):
            method = "全塔均值" if item["aggregation"] == "mean" else "最高 10 基均值"
            rows.append(
                f"| {code} | {method} | {item['exposure_threshold']:.2f} | "
                f"{'开' if item['history_enabled'] else '关'} | {item['severity_multiplier']:.1f} | "
                f"{item['red']} | {item['orange']} | {item['exposed_towers']} | "
                f"{_format_hit_rate(item['diagnostic_hit_rate'])} |"
            )
    else:
        reason = compare["reason"] if compare else "本次调用未传入独立测试段（test 段）对照数据。"
        rows.append(
            f"当前主起报帧归属为 **{split['label']}**；独立测试段（test 段，帧 2435..2783）对照状态：{reason}"
        )

    rows.extend(
        [
            "",
            "## 四、业务边界与数据溯源",
            "",
            *_boundary_lines(),
            "",
            (
                "防雷措施关联遵循 10 kV 配电线路适用电压等级过滤规则（已剔除仅适用于更高电压等级的条目）。"
                "数据依据为该版 `manifest.json`、`predictions`、`tables` 和 `events`，"
                "同源原子复算入口为 `scripts/04_line_risk.py`。"
            ),
        ]
    )
    return "\n".join(rows) + "\n"


render = render_sensitivity


def render_brief(bundle: dict) -> str:
    """Render results/line_risk_brief.md (one-page concise operational line risk brief)."""
    version = bundle["version"]
    mode = bundle["mode"]
    forecast = bundle["forecast"]
    ranking = bundle["ranking"]
    sensitivity = bundle["sensitivity"]
    grid = bundle["grid_stats"]
    split = bundle["split"]
    obs_bundle = bundle["observations"]
    details = bundle["line_details"]
    measures_by_level = bundle["measures_by_level"]
    regulations = bundle["regulations"]
    compare = bundle["compare"]

    dist = ranking["level_distribution"]
    rank_rows = ranking["rank"]
    has_red_orange = (dist["red"] + dist["orange"]) > 0
    total_exposed = sum(r["exposed_towers"] for r in rank_rows)
    total_towers = sum(r["tower_count"] for r in rank_rows)
    focus_ids = bundle["focus_lines"]
    focus_rows = [r for r in rank_rows if r["line_id"] in set(focus_ids)]
    calibration = forecast.get("calibration") or "未标注"
    hit_rate = _format_hit_rate(sensitivity["items"][0]["diagnostic_hit_rate"])

    rows = [
        "# 10 kV 配电线路雷电风险一页简报",
        "",
        f"> **样本声明**：{SAMPLE_STATEMENT}（仅用于教学实训与走廊风险排序研判，不作生产调度指令）。  ",
        (
            "> **数据来源**：本次使用合成测试数据，仅验证程序行为。"
            if mode == "fixture"
            else "> **数据来源**：正式发布包校准后、未平滑 2 km 格点概率与同版数仓实况/台账。"
        ),
        "",
        "## 一、版本溯源与分段归属",
        "",
        "| 溯源字段 | 当前取值 | 口径说明 |",
        "|---|---|---|",
        f"| 数据版本 / 模型版本 | `{version}` / `{forecast['model_version']}` | 校准方式 `{calibration}`，同头格点告警阈值 `{forecast['threshold']:g}` |",
        f"| 预报产品 / 预报头 | `{forecast['product']}` / `head={forecast['head']}` | 网格规模 `65×71 = 4,615` 格（分辨率 `2 km × 2 km`） |",
        f"| 请求时刻 → 对齐起报帧 | `{forecast['requested_time']}` → `{forecast['frame_time']}` | 对齐全局帧号 `frame_id={forecast['frame_id']}`（向下取整至 15 min 帧） |",
        f"| 有效预报时间窗 | `[{forecast['valid_start']}, {forecast['valid_end']})` | 事后有效窗红橙走廊诊断命中率：`{hit_rate}`（仅作复盘，不参与起报研判） |",
        f"| 时段切分属性 | **{split['label']}** | {split['range_text']}；与**独立测试段（test 段）**严格区分 |",
        "",
        "## 二、全域与走廊态势摘要",
        "",
        (
            f"- **线路风险等级分布（共 {len(rank_rows)} 条在运线路）**：**{_distribution_summary(dist)}**"
            "（分级下界：红 `≥ 0.50`、橙 `≥ 0.35`、黄 `≥ 0.20`，其余为蓝，均按未舍入原分判定）。"
        ),
        (
            f"- **暴露杆塔规模估计**：全网合计 **`{total_exposed} / {total_towers}` 基**（杆塔所在 2 km 格点未平滑概率 `≥ 0.35`；"
            "**该指标仅用于巡检人力与运维投放规模估计**，不代表具体杆塔受雷击数量）。"
        ),
        (
            f"- **全域 2 km 格点概率背景**：全域均值 `{grid['prob_mean']:.4%}`，峰值 `{grid['prob_max']:.4%}`；"
            f"达到同头模型阈值（`{grid['threshold']:g}`）共 `{grid['cells_ge_threshold']}` 格，"
            f"达到暴露阈值（`0.35`）共 `{grid['cells_ge_expose']}` 格。"
        ),
    ]

    if obs_bundle["available"] and obs_bundle["domain"] is not None:
        d_obs = obs_bundle["domain"]
        d_peak = f"{d_obs['max_abs_ka']:g} kA" if d_obs.get("max_abs_ka") is not None else "无（0 次落雷）"
        corridor_obs_parts = [
            f"`{lid}` {_format_obs_cell(obs_bundle['by_line'].get(lid))}" for lid in focus_ids
        ]
        rows.extend(
            [
                (
                    f"- **起报前 1 小时全域实况背景**（`[{obs_bundle['start']}, {obs_bundle['end']})`）："
                    f"入格落雷 **`{d_obs['total_strokes']:,}` 次**，活跃网格 **`{d_obs['active_cells']}` 格**，"
                    f"正闪 `{d_obs['positive']:,}` 次、负闪 `{d_obs['negative']:,}` 次，最大绝对雷电流 `{d_peak}`。"
                ),
                f"- **重点走廊起报前 1 小时实况活动**：{'；'.join(corridor_obs_parts)}。",
            ]
        )
    else:
        rows.append(f"- **起报前 1 小时实况背景**：{obs_bundle['reason']}")

    rows.extend(
        [
            "",
            f"## 三、重点走廊优先巡检排序表（Top {len(focus_rows)}）",
            "",
            f"对高风险重点走廊统一执行合规运维表述：**{PRIORITY_GUIDANCE}**。",
            "",
            "| 排序 | 线路 | 风险分 (`risk_score`) | 等级 | 暴露塔数 / 总塔数 | 逐塔概率均值 (`tower_prob_mean`) | 起报前1h走廊实况 | 主要高概率走廊格点贡献（`getLineDetail`） | 运维建议口径 |",
            "|---:|---|---:|---|---:|---:|---|---|---|",
        ]
    )
    for idx, r in enumerate(focus_rows, 1):
        lid = r["line_id"]
        contrib_text = _format_top_contributions(details[lid], limit=2)
        obs_text = _format_obs_cell(obs_bundle["by_line"].get(lid)) if obs_bundle["available"] else "实况暂缺"
        guidance = _corridor_guidance(r["risk_level"], is_top_fallback=(not has_red_orange and idx == 1))
        rows.append(
            f"| {idx} | {lid} | {r['risk_score']:.4f} | {LEVELS[r['risk_level']]} | "
            f"{r['exposed_towers']} / {r['tower_count']} | {r['tower_prob_mean']:.6f} | "
            f"{obs_text} | {contrib_text} | {guidance} |"
        )

    rows.extend(["", "## 四、独立测试段（test 段）同产品同头对照摘要", ""])
    if compare.get("status") == "ready":
        cf = compare["forecast"]
        cr = compare["ranking"]
        cs = compare["sensitivity"]
        cdist = cr["level_distribution"]
        c_rank = cr["rank"]
        c_has_ro = (cdist["red"] + cdist["orange"]) > 0
        c_exposed = sum(r["exposed_towers"] for r in c_rank)
        c_towers = sum(r["tower_count"] for r in c_rank)
        c_hit = _format_hit_rate(cs["items"][0]["diagnostic_hit_rate"])
        c_obs_bundle = compare["observations"]
        if c_obs_bundle["available"] and c_obs_bundle["domain"] is not None:
            co = c_obs_bundle["domain"]
            c_obs_summary = (
                f"`[{c_obs_bundle['start']}, {c_obs_bundle['end']})` 入格落雷 `{co['total_strokes']:,}` 次 / "
                f"活跃 `{co['active_cells']}` 格"
            )
        else:
            c_obs_summary = c_obs_bundle["reason"] or "实况暂缺"

        rows.extend(
            [
                (
                    f"主起报帧 `{forecast['frame_time']}` 属于 **{split['label']}**；为保持评估口径诚实透明，"
                    f"以下同步列出 **{compare['split']['label']}** 代表时刻 `{cf['frame_time']}`"
                    f"（帧 `{cf['frame_id']}`，有效窗 `[{cf['valid_start']}, {cf['valid_end']})`，"
                    f"同产品 `{cf['product']}` / `head={cf['head']}` / 模型 `{cf['model_version']}`）的独立样本外表现："
                ),
                "",
                (
                    f"- **测试段等级分布与暴露规模**：**{_distribution_summary(cdist)}**；"
                    f"暴露杆塔合计 **`{c_exposed} / {c_towers}` 基**（仅作巡检人力规模估计）；"
                    f"起报前 1 小时全域实况：{c_obs_summary}；事后有效窗诊断命中率：`{c_hit}`。"
                ),
                "",
                "| 测试段排序 | 线路 | 风险分 | 等级 | 暴露塔数 / 总塔数 | 逐塔概率均值 | 走廊处置口径 |",
                "|---:|---|---:|---|---:|---:|---|",
            ]
        )
        c_top_n = min(len(c_rank), max(3, cdist["red"] + cdist["orange"]))
        for idx, r in enumerate(c_rank[:c_top_n], 1):
            guidance = _corridor_guidance(r["risk_level"], is_top_fallback=(not c_has_ro and idx == 1))
            rows.append(
                f"| {idx} | {r['line_id']} | {r['risk_score']:.4f} | {LEVELS[r['risk_level']]} | "
                f"{r['exposed_towers']} / {r['tower_count']} | {r['tower_prob_mean']:.6f} | {guidance} |"
            )
    else:
        rows.append(
            f"主起报帧归属为 **{split['label']}**；独立测试段（test 段）对照说明：{compare['reason']}"
        )

    rows.extend(
        [
            "",
            "## 五、分级防雷运维建议与业务边界声明",
            "",
            "按 10 kV 线路适用电压等级关联本地措施库与规程索引（已自动剔除仅适用更高电压等级的不适用措施）：",
            "",
        ]
    )
    lines_by_level = {
        lv: [r["line_id"] for r in rank_rows if r["risk_level"] == lv] for lv in LEVELS
    }
    for lv in ("red", "orange", "yellow", "blue"):
        matched_lines = lines_by_level[lv]
        line_scope = "、".join(matched_lines) if matched_lines else "当前帧 0 条，预置分级响应口径"
        rows.append(f"- **{LEVELS[lv]}色等级（{line_scope}）**：")
        items = measures_by_level.get(lv) or []
        if not items:
            rows.append("  - 当前无匹配 10 kV 适用防雷措施。")
            continue
        for m in items[:3] if lv in ("yellow", "blue") else items[:5]:
            reg_parts = []
            for rid in m.get("reg_ids") or []:
                reg = regulations.get(rid)
                if reg:
                    reg_parts.append(f"`{rid}` {reg['code']}《{reg['title']}》")
                else:
                    reg_parts.append(f"`{rid}`")
            reg_suffix = f"（关联规程：{'、'.join(reg_parts)}）" if reg_parts else ""
            rows.append(
                f"  - `{m['measure_id']}` [{m['category']} | 适用 {m['applicable_voltage']}] "
                f"{m['measure_text']} —— 来源：{m['citation']}{reg_suffix}"
            )

    rows.extend(
        [
            "",
            "### 业务与技术红线边界声明（必读）",
            "",
            *_boundary_lines(),
            "",
            (
                f"同源生成自快照版本 `{version}`（`manifest.json`、`predictions`、`tables`、`events`），"
                "复算入口：`scripts/04_line_risk.py`。"
            ),
        ]
    )
    return "\n".join(rows) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="按指定起报时刻在单次只读快照会话中同源原子生成线路风险敏感性报告与一页风险简报。"
    )
    parser.add_argument("--time", required=True, help="主起报时刻（自动向下对齐 15 min 帧）")
    parser.add_argument("--product", default="near", help="预测产品代码：near / h3x8 / h1x24")
    parser.add_argument("--head", type=int, default=1, help="预测输出头索引")
    parser.add_argument(
        "--compare-time",
        default=None,
        help=f"独立测试段对照起报时刻（默认 {DEFAULT_COMPARE_TIME}）",
    )
    parser.add_argument(
        "--no-compare",
        action="store_true",
        help="关闭独立测试段对照查询",
    )
    parser.add_argument("--smoke", action="store_true", help="允许显式测试包，仅写入隔离目录")
    args = parser.parse_args(argv)
    compare_explicit = args.compare_time is not None
    compare_time = DEFAULT_COMPARE_TIME if args.compare_time is None else args.compare_time

    configure()
    with closing(Queries.load()) as q:
        if q.mode != "release" and not (args.smoke and q.mode == "fixture"):
            print("未加载正式预测，保留已有敏感性报告与风险简报，本次未验。")
            return 1
        output = Path(os.getenv("THUNDER_RESULTS_DIR", ROOT / "results"))
        if args.smoke:
            output = output / "runtime" / "smoke" / uuid4().hex
        sens_path = output / "line_risk_sensitivity.md"
        brief_path = output / "line_risk_brief.md"
        run_tag = uuid4().hex
        temp_sens = output / f".{run_tag}.sensitivity.tmp"
        temp_brief = output / f".{run_tag}.brief.tmp"
        try:
            bundle = collect_snapshot_bundle(
                q,
                time=args.time,
                product=args.product,
                head=args.head,
                compare_time=compare_time,
                no_compare=args.no_compare,
                compare_explicit=compare_explicit,
            )
            sens_text = render_sensitivity(
                bundle["sensitivity"],
                bundle["forecast"],
                bundle["ranking"],
                bundle["mode"],
                compare=bundle["compare"],
            )
            brief_text = render_brief(bundle)
            output.mkdir(parents=True, exist_ok=True)
            temp_sens.write_text(sens_text, encoding="utf-8")
            temp_brief.write_text(brief_text, encoding="utf-8")
            os.replace(temp_sens, sens_path)
            os.replace(temp_brief, brief_path)
            print(
                f"已生成 {sens_path.name} 与 {brief_path.name}，来源 {q.mode}，版本 {q.version}。"
            )
            return 0
        except ThunderError as exc:
            print(exc.message)
        except OSError:
            print("写入正式报告失败，请检查结果目录权限。")
        finally:
            temp_sens.unlink(missing_ok=True)
            temp_brief.unlink(missing_ok=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
