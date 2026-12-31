# ruff: noqa: N999  -- required assignment filename
"""Independent operator entry point for the seven sensitivity runs."""

from __future__ import annotations

import argparse
import os
import sys
from contextlib import closing
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "src"))

from server.settings import configure
from thunder.application.queries import Queries
from thunder.exceptions import ThunderError


def render(data, forecast, ranking, mode):
    rows = [
        "# 线路雷电风险敏感性分析",
        "",
        "某地区电网 10 kV 线路脱敏样本（2026），仅供教学实训。",
        "本次使用合成测试数据，仅验证程序行为。"
        if mode == "fixture"
        else "本次使用正式发布的校准后、未平滑概率。",
        "",
        f"数据版 {data['version']}，模型 {data['model_version']}，产品 {data['product']}，头 {data['head']}。",
        (
            f"请求时间 {forecast['requested_time']}，起报 {data['frame_time']}（帧 {data['frame_id']}），"
            f"有效窗 [{forecast['valid_start']}, {forecast['valid_end']})。"
        ),
        f"格点告警阈值 {forecast['threshold']:g} 取自同头清单，暴露阈值和风险等级阈值另计。",
        "",
        "## 基准排行",
        "",
        (
            "按全部杆塔概率均值乘以电压系数、静态历史系数计算原分。"
            "按未舍入分数降序，同分按线路号升序。红、橙、黄下界为 0.50、0.35、0.20。"
        ),
        "",
        "| 线路 | 风险分 | 等级 | 暴露数 / 总塔数 | 均值 | 电压系数 | 历史系数 |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    levels = {"red": "红", "orange": "橙", "yellow": "黄", "blue": "蓝"}
    for r in ranking["rank"]:
        rows.append(
            f"| {r['line_id']} | {r['risk_score']:.4f} | {levels[r['risk_level']]} | "
            f"{r['exposed_towers']} / {r['tower_count']} | {r['tower_prob_mean']:.6f} | "
            f"{r['voltage_factor']:g} | {r['history_factor']:g} |"
        )
    rows.extend(
        [
            "",
            "## 单因素对照",
            "",
            "首行为基准。其余每组只改变一个参数，暴露数始终按全部杆塔计。",
            "",
            "| 聚合方式 | 暴露阈值 | 历史系数 | 严重度 | 红线 | 橙线 | 暴露数 | 诊断命中率 |",
            "|---|---:|---|---:|---:|---:|---:|---:|",
        ]
    )
    for item in data["items"]:
        share = item["diagnostic_hit_rate"]
        rate = "不可计算" if share is None else f"{share:.2%}"
        method = "全塔均值" if item["aggregation"] == "mean" else "最高 10 基均值"
        rows.append(
            f"| {method} | {item['exposure_threshold']:.2f} | {'开' if item['history_enabled'] else '关'} | "
            f"{item['severity_multiplier']:.1f} | {item['red']} | {item['orange']} | {item['exposed_towers']} | {rate} |"
        )
    rows.extend(
        [
            "",
            (
                "诊断命中率按红橙线路中有效窗内走廊至少一格有实况落雷的线路占比计算。"
                "缺完整实况或无红橙告警时不可计算。该指标仅供事后复盘。"
                "2 km 网格无法定位单塔雷击，风险分不能解释为跳闸概率。"
            ),
            "",
            (
                "数据依据为该版 manifest.json、predictions、tables 和 events。"
                "复算入口为 scripts/04_line_risk.py。"
            ),
        ]
    )
    return "\n".join(rows) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description="按指定起报时刻生成七组单因素敏感性分析。")
    parser.add_argument("--time", required=True)
    parser.add_argument("--product", default="near")
    parser.add_argument("--head", type=int, default=1)
    parser.add_argument("--smoke", action="store_true", help="允许显式测试包，仅写入隔离目录")
    args = parser.parse_args(argv)
    configure()
    with closing(Queries.load()) as q:
        if q.mode != "release" and not (args.smoke and q.mode == "fixture"):
            print("未加载正式预测，保留已有敏感性报告，本次未验。")
            return 1
        params = {"time": args.time, "product": args.product, "head": args.head}
        output = Path(os.getenv("THUNDER_RESULTS_DIR", ROOT / "results"))
        if args.smoke:
            output = output / "runtime" / "smoke" / uuid4().hex
        path = output / "line_risk_sensitivity.md"
        temp = output / f".{uuid4().hex}.tmp"
        try:
            text = render(
                q.call("getSensitivity", **params),
                q.call("getForecast", **params),
                q.call("getLines", **params),
                q.mode,
            )
            output.mkdir(parents=True, exist_ok=True)
            temp.write_text(text, encoding="utf-8")
            os.replace(temp, path)
            print(f"已生成 {path.name}，来源 {q.mode}，版本 {q.version}。")
            return 0
        except ThunderError as exc:
            print(exc.message)
        except OSError:
            print("写入正式报告失败，请检查结果目录权限。")
        finally:
            temp.unlink(missing_ok=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
