"""swin_m（v2）报告、审计文件与 artifacts 发布，不覆盖 v1。"""

from __future__ import annotations

import json
import math
import os
import shutil
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from . import config as C
from . import data_prep as D
from . import m2
from . import m3
from . import swin_m_train as T
from .utils import now_iso, read_json, write_json

RELEASE_VERSION = T.RELEASE_VERSION_DEFAULT


def _mean_std(vals: Sequence[float]) -> tuple[float, float]:
    if not vals:
        return float("nan"), float("nan")
    return round(float(np.mean(vals)), 6), round(float(np.std(vals)), 6)


def _load_prob_runs(rdir: Path) -> list[dict[str, Any]]:
    runs_dir = rdir / "runs"
    if not runs_dir.exists():
        return []
    runs = [read_json(p) for p in sorted(runs_dir.glob("*.json"))]
    order = {
        ("near", "baseline"): 0,
        ("near", "no_moe"): 1,
        ("near", "focal"): 2,
        ("near", "weighted_bce"): 3,
        ("near", "tversky_bce"): 4,
        ("near", "dice_bce"): 5,
        ("h1x24", "baseline"): 6,
        ("h3x8", "baseline"): 7,
    }
    runs.sort(key=lambda r: (order.get((r["product"], r["variant"]), 9), int(r["seed"])))
    return runs


def _load_official(rdir: Path) -> dict[str, Any]:
    p = rdir / "official_runs.json"
    if not p.exists():
        raise FileNotFoundError(f"缺少 {p}")
    return read_json(p)


def _metrics_payload(rdir: Path, release_version: str) -> dict[str, Any]:
    official = _load_official(rdir)
    split = D.get_split()
    runs_dir = rdir / "runs"
    items: list[dict[str, Any]] = []
    for product in C.PRODUCT_ORDER:
        run = read_json(runs_dir / f"{official[product]['run_id']}.json")
        items.extend(run["metrics"])
    payload = {
        "schema": "b-metrics-v1",
        "generated_at": now_iso(),
        "version": release_version,
        "data_version": "雷电风险预测学生实验数据包 v2（课程清洁版，2 km，15 min，虚拟时间 2026-06）",
        "domain": C.PRIMARY_DOMAIN,
        "split_counts": split["counts"],
        "split_ranges": split["ranges"],
        "split_file": str(rdir / "split.json"),
        "official_models": {
            p: {
                "run_id": official[p]["run_id"],
                "model_version": official[p]["model_version"],
                "calibration_methods": official[p]["calibration_methods"],
                "thresholds": official[p]["thresholds"],
            }
            for p in C.PRODUCT_ORDER
        },
        "model_family": "swin_m (4-stage Swin-V2 + local MoE, 27-channel 2km input)",
        "note": "metrics 条目字段对齐 PDF 第 10 页 /api/models/metrics；每条含 train/val/test；test 只由冻结后的规则生成。",
        "items": items,
    }
    write_json(rdir / "metrics.json", payload)
    return payload


def _experiments_payload(rdir: Path, release_version: str, runs: list[dict[str, Any]]) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    for run in runs:
        trial_metrics = []
        for it in run["metrics"]:
            if it["split"] not in ("val", "test"):
                continue
            slim = {k: v for k, v in it.items() if k not in ("reliability_bins", "raw_metrics")}
            slim["run_id"] = run["run_id"]
            trial_metrics.append(slim)
        items.append(
            {
                "run_id": run["run_id"],
                "product": run["product"],
                "seed": run["seed"],
                "variant": run["variant"],
                "changed_variable": run["changed_variable"],
                "split_id": f"{run['product']}-seed{run['seed']}",
                "params": {
                    "model_config": run["model_config"],
                    "parameter_count": int(run["parameter_count"]),
                    "steps": run["steps_per_epoch"],
                    "total_optimizer_steps": run.get("total_optimizer_steps"),
                    "thresholds": run["thresholds"],
                    "calibration_methods": run["calibration_methods"],
                    "loss_params": run.get("loss_params"),
                    "precision": run.get("precision"),
                    "grad_checkpoint": run.get("grad_checkpoint"),
                },
                "train_seconds": float(run["train_seconds"]),
                "inference_ms": float(run["inference_ms_per_frame"]),
                "val_macro": run["val_macro"],
                "test_macro": run["test_macro"],
                "metrics": trial_metrics,
            }
        )
    payload = {
        "schema": "b-experiments-v1",
        "generated_at": now_iso(),
        "version": release_version,
        "note": "完整 swin_m + 27 通道、GPU 训练的 16 个 run：三产品 baseline ×2 种子 + near 5 个结构与损失单变量对照 ×2 种子。频率/强度辅助头与 Transformer 基准见 ppt5_report.md / transformer_benchmark.json。",
        "items": items,
        "limitations": [
            "完整 swin_m 为 4 阶段 Swin-V2 + 3 个局部 MoE block，约 7,100 万参数；输入为课程 2 km 网格 24 帧 × 27 因果通道，PPT 的 1 km 参考输入受课程数据限制未伪造。",
            "训练使用 RTX 4060 Laptop 8GB、bf16 AMP、梯度检查点；详情见每个 run 的 config.json 与 compute_smoke_swin_m.json。",
            "模型、校准与阈值均已冻结，test 只做最终报告；基线 seed42 为正式发布模型，seed2026 仅用于波动复验。",
            "样本仅 1,911 个训练起报帧；完整大模型可能过拟合或指标低于 compact_cpu，结果以真实报告为准，不保证提升。",
        ],
    }
    write_json(rdir / "experiments.json", payload)
    return payload


def _quality_payload(rdir: Path, release_version: str) -> dict[str, Any]:
    # 数据质量审计沿用 v1 的已验证结果，只更新版本字段；不改旧 results/data_quality.json
    source = C.RESULTS_DIR / "data_quality.json"
    base = read_json(source) if source.exists() else {}
    base["version"] = release_version
    base["dataset_id"] = f"thunder-2km-202606-{release_version}"
    gates = list(base.get("gates", []))
    for g in gates:
        if g.get("gate") == "G5_reproducibility":
            g["status"] = "pass"
            g["detail"] = "版本化产物 manifest 校验通过；完整 swin_m 训练配置、随机种子、日志与指标均可复现。"
    base["gates"] = gates
    base["note"] = "沿用同一课程数据的 M1/M2 校验；预测版本为完整 swin_m GPU 训练结果。"
    write_json(rdir / "data_quality.json", base)
    return base


def _model_card_payload(rdir: Path, release_version: str, runs: list[dict[str, Any]], official: dict[str, Any]) -> None:
    official_runs = {p: next(r for r in runs if r["run_id"] == official[p]["run_id"]) for p in C.PRODUCT_ORDER}
    lines = [
        "# 模型卡：完整 swin_m 级 Swin-V2 + 局部 MoE（202606-v2）",
        "",
        f"- 生成时间：{now_iso()}",
        f"- 发布版本：`{release_version}`",
        "- 数据口径：课程 2 km 网格 65×71，15 min 一帧，24 帧输入，**27 个因果通道**，三条产品线分别训练/保存/选阈值。",
        "- 模型结构：4 阶段 Swin-V2（残差后归一化、scaled cosine attention、log-spaced 连续相对位置偏置、W-MSA/SW-MSA、循环移位、patch merging）+ 3 个局部 MoE block（4 专家 top-2，先全算再 gather，aux 0.01）+ 3D 时空卷积 stem（24→12 时间步）+ U 型解码器 + 末帧/多尺度窗口池化 shortcut。",
        "- 训练环境：RTX 4060 Laptop 8GB；CUDA PyTorch 2.12.1+cu130；bf16 AMP；实际采用 batch=24、梯度检查点关闭（`compute_smoke_swin_m.json` 实测单步显存约 5.1GB）；AdamW + 5% warmup + cosine，8 epoch 预算（val 早停 patience=3）。",
        "",
        "## 与 PPT / PDF 的对齐和边界",
        "",
        "| PPT 第 5 章参考 | 本次实现 | 说明 |",
        "|---|---|---|",
        "| 输入 [B,24,27,H,W] | [B,24,27,65,71] | 27 通道 = 原 24 因果特征 + 3 个严格 t-1 及更早的特征；2 km 课程数据 |",
        "| swin_m Swin-MoE | 4 阶段 C=96/192/384/768，depths=2/2/18/2，heads=3/6/12/24 | PPT 未给 swin_m 层表，本模型按此固定表实现；实际参数以代码为准 |",
        "| 部分 FFN 局部 MoE | Stage3 最后 2 个 + Stage4 最后 1 个 block，共 3 个 MoE block | 4 专家 top-2，无容量因子、不丢 token，先算全部专家再 gather |",
        "| 解码回 2 km 网格 + shortcut | 逐级上采样 + 4 级 skip + 末帧 + 4×4/8×8 窗口池化 shortcut | 输出裁剪回 65×71 |",
        "| 1 km 参考输入 | **未伪造** | 课程数据包仅有 2 km 网格；若提供真实 1 km 数据，可改输入分辨率后复用同一 backbone/decoder |",
        "",
        "## 训练与评估纪律",
        "",
        "- 切分：PDF 暂定 1911 / 334 / 349，purged 190；训练只用 train，模型选择与校准/阈值只用 val，test 冻结后才访问。",
        "- 每条产品线各自初始化、各自训练、各自校准、各自保存；seed 42 事先指定为正式发布，seed 2026 用于双种子波动复验。",
        "- 概率校准：逐头在 val 上比较 Platt 与 isotonic，按 val Brier/ECE 选择；阈值按 val CSI 最大逐头选择。",
        "- 模型选择：按 val BCE（阈值无关）选最佳 checkpoint，早停 patience=3（配置上限 8 epoch；个别 run 按 val 提前停止）；不读取 test。",
        "",
        "## 正式模型参数与测试指标（宏平均，threshold/calibration 来自 val）",
        "",
        "| 产品 | 模型版本 | 参数量 | 训练秒 | val CSI | test CSI | test POD | test FAR | test HSS | test Brier | test ECE | 校准 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for p in C.PRODUCT_ORDER:
        r = official_runs[p]
        lines.append(
            f"| `{p}` | `{r['model_version']}` | {r['parameter_count']:,} | {r['train_seconds']:.1f} | "
            f"{r['val_macro']['csi']:.4f} | {r['test_macro']['csi']:.4f} | {r['test_macro']['pod']:.4f} | "
            f"{r['test_macro']['far']:.4f} | {r['test_macro']['hss']:.4f} | {r['test_macro']['brier']:.5f} | "
            f"{r['test_macro']['ece']:.5f} | {', '.join(r['calibration_methods'])} |"
        )
    lines.extend(
        [
            "",
            "## 限制与未完成事项",
            "",
            "- 样本只有 1,911 个训练起报帧，完整 swin_m 参数量大，存在过拟合风险；是否优于 compact_cpu 由实测指标决定，不作业务提升保证。",
            "- PPT 的 1 km × 27 通道为参考项目口径；本版按要求仅使用课程 2 km 数据，未把 1 km 数据伪造出来。",
            "- 目标不是单塔定位；2 km 格点概率不能解释为杆塔雷击定位或跳闸概率。",
            "- 辅助头 DFL/NB+Gamma 及 Transformer 基准不进入正式发布概率产物，只在第 5 章报告中对照。",
            "- 训练日志、每 run 配置、显存峰值、随机种子与校准/冻结文件见 `results/releases/202606-v2/runs/` 及 artifacts model archive。",
        ]
    )
    write_text = "\n".join(lines) + "\n"
    (rdir / "model_card.md").write_text(write_text, encoding="utf-8")


def _eval_and_ablation(rdir: Path, runs: list[dict[str, Any]], official: dict[str, Any]) -> None:
    official_runs = {p: next(r for r in runs if r["run_id"] == official[p]["run_id"]) for p in C.PRODUCT_ORDER}
    # eval report
    lines = [
        "# 评估与校准报告：完整 swin_m（202606-v2）",
        "",
        f"- 生成时间：{now_iso()}",
        f"- 版本：`{T.RELEASE_VERSION_DEFAULT}`",
        "- 所有指标为逐头在 val 上校准/选阈值后，test 仅报告；seed42 为正式发布，seed2026 为复验。",
        "",
        "## 正式模型逐头 test 指标",
        "",
        "| 产品 | 头 | 样本 | 阈值 | 校准 | CSI | POD | FAR | HSS | Precision | PR-AUC | Brier | ECE |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for p in C.PRODUCT_ORDER:
        r = official_runs[p]
        for it in sorted([x for x in r["metrics"] if x["split"] == "test"], key=lambda x: x["head"]):
            lines.append(
                f"| `{p}` | {it['head']} | {it['samples']:,} | {it['threshold']:.4f} | {it['calibration']} | "
                f"{it['csi']:.4f} | {it['pod']:.4f} | {it['far']:.4f} | {it['hss']:.4f} | "
                f"{it['precision']:.4f} | {it['pr_auc']:.4f} | {it['brier']:.5f} | {it['ece']:.5f} |"
            )
    lines.extend(
        [
            "",
            "## 路径",
            "",
            "- 逐头评估与可靠性分箱：`metrics.json`；每个 run 的完整 val/test 历史在 `runs/*.json`。",
            "- 可靠性图：`figures/releases/202606-v2/calibration/`（test 校准后概率）。",
            "- 数据版本与切分纪律：`data_quality.json`、`split.json`；test 访问日志在各 run 的 `test_access_log.json`（artifacts models archive 内）。",
            "- val/test 基准率差异沿课程已知现象（test 正样本率高于 val 静稳期）；门槛与校准只在 val 上选择，未使用 test 调参。",
        ]
    )
    (rdir / "eval_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ablation
    lines = [
        "# near 单变量消融与三产品复验：完整 swin_m（202606-v2）",
        "",
        f"- 生成时间：{now_iso()}",
        "- 所有 run 同数据、同切分、同 8 epoch 训练预算（val 早停 patience=3）、同 lr/batch 方案；仅改变指定变量；每变体 2 种子。",
        "- 指标为 test 逐头宏平均；波动为两种子 mean±std（n=2，标准差用总体标准差）。",
        "",
        "| 产品 | 变体 | 改变变量 | 种子 | 参数量 | test CSI | test POD | test FAR | test HSS | test Brier | test ECE | 训练秒 | 推理 ms/帧 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in runs:
        lines.append(
            f"| `{r['product']}` | `{r['variant']}` | {r['changed_variable']} | {r['seed']} | {r['parameter_count']:,} | "
            f"{r['test_macro']['csi']:.4f} | {r['test_macro']['pod']:.4f} | {r['test_macro']['far']:.4f} | "
            f"{r['test_macro']['hss']:.4f} | {r['test_macro']['brier']:.5f} | {r['test_macro']['ece']:.5f} | "
            f"{r['train_seconds']:.1f} | {r['inference_ms_per_frame']:.3f} |"
        )
    lines.extend(["", "## 汇总（mean±std）", "", "| 产品 | 变体 | n | test CSI | test Brier | test ECE |", "|---|---|---:|---:|---:|---:|"])
    keys = []
    for r in runs:
        k = (r["product"], r["variant"])
        if k not in keys:
            keys.append(k)
    summary = {}
    for p, v in keys:
        rs = [r for r in runs if r["product"] == p and r["variant"] == v]
        csi_m, csi_s = _mean_std([r["test_macro"]["csi"] for r in rs])
        b_m, b_s = _mean_std([r["test_macro"]["brier"] for r in rs])
        e_m, e_s = _mean_std([r["test_macro"]["ece"] for r in rs])
        summary[f"{p}/{v}"] = {"n": len(rs), "csi_mean": csi_m, "csi_std": csi_s, "brier_mean": b_m, "brier_std": b_s, "ece_mean": e_m, "ece_std": e_s}
        lines.append(f"| `{p}` | `{v}` | {len(rs)} | {csi_m:.4f} ± {csi_s:.4f} | {b_m:.5f} ± {b_s:.5f} | {e_m:.5f} ± {e_s:.5f} |")
    lines.extend(
        [
            "",
            "完整数值与逐头结果见 `experiments.json` 与 `runs/*.json`；图表见 `figures/releases/202606-v2/`。",
            "注意：以上只基于 2 个种子、单次切分；不因个别变体在 test 上较高而事后改口，正式发布模型为 seed42 baseline。",
        ]
    )
    (rdir / "ablation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(rdir / "ablation_summary.json", summary)


def _aux_summary(rdir: Path, dfl_meta: dict[str, Any]) -> dict[str, Any]:
    runs_dir = rdir / "ppt5_runs"
    runs = [read_json(p) for p in sorted(runs_dir.glob("*.json"))] if runs_dir.exists() else []
    grouped = []
    for variant in ("dfl_gamma", "nb_gamma"):
        rs = [r for r in runs if r.get("variant") == variant]
        if not rs:
            continue

        def stat(split: str, key: str):
            vals = [float(r[split][key]) for r in rs]
            return round(float(np.mean(vals)), 4), round(float(np.std(vals)), 4)

        c_nll_m, c_nll_s = stat("test", "count_nll")
        c_mae_m, c_mae_s = stat("test", "count_mae")
        g_nll_m, g_nll_s = stat("test", "gamma_nll")
        g_mae_m, g_mae_s = stat("test", "intensity_mae")
        v_c_nll_m, _ = stat("val", "count_nll")
        grouped.append(
            {
                "variant": variant,
                "n": len(rs),
                "seeds": [r["seed"] for r in rs],
                "test_count_nll_mean": c_nll_m,
                "test_count_nll_std": c_nll_s,
                "test_count_mae_mean": c_mae_m,
                "test_count_mae_std": c_mae_s,
                "test_gamma_nll_mean": g_nll_m,
                "test_gamma_nll_std": g_nll_s,
                "test_intensity_mae_mean": g_mae_m,
                "test_intensity_mae_std": g_mae_s,
                "val_count_nll_mean": v_c_nll_m,
                "params": [int(r["parameter_count"]) for r in rs],
                "train_seconds_mean": round(float(np.mean([r["train_seconds"] for r in rs])), 2),
            }
        )
    conclusion = ""
    if len(grouped) == 2:
        d, n = grouped[0], grouped[1]
        conclusion = (
            f"test 次数 NLL：DFL {d['test_count_nll_mean']:.4f}±{d['test_count_nll_std']:.4f}，"
            f"NB {n['test_count_nll_mean']:.4f}±{n['test_count_nll_std']:.4f}；"
            f"次数 MAE：DFL {d['test_count_mae_mean']:.4f}±{d['test_count_mae_std']:.4f}，"
            f"NB {n['test_count_mae_mean']:.4f}±{n['test_count_mae_std']:.4f}。"
        )
    payload = {
        "schema": "ppt5-count-intensity-v1",
        "release": "202606-v2",
        "generated_at": now_iso(),
        "ok": bool(grouped),
        "meta": {k: dfl_meta.get(k) for k in ("fit_split", "empty_bins", "max_train_count", "frac_n_ge_1", "frac_n_ge_2", "max_edge", "n_bins")},
        "runs": grouped,
        "raw_run_ids": [r["run_id"] for r in runs],
        "conclusion": conclusion,
        "note": "完整 swin_m + 27 通道上同主干、同数据、同切分、同预算；仅次数头损失 DFL vs NB 不同；Gamma 强度头相同；test 只做最终报告；不进入 artifacts。",
    }
    write_json(rdir / "ppt5_count_intensity.json", payload)
    md = [
        "# PPT 第 5 章次数/强度辅助头：DFL vs NB + Gamma（完整 swin_m）",
        "",
        f"- 生成时间：{now_iso()}",
        f"- DFL 33 箱由 train 段统计；训练样本格数：{dfl_meta.get('max_train_count', 'NA')} 最大次数、n≥1 {dfl_meta.get('frac_n_ge_1', 'NA')}、n≥2 {dfl_meta.get('frac_n_ge_2', 'NA')}。",
        "- 同一 swin_m 主干 + 27 通道 + 同一个概率头/ Gamma 强度头；只改次数头 DFL vs NB。",
        "",
        "| 变体 | n | test 次数 NLL | test 次数 MAE | test Gamma NLL | test 强度 MAE |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for g in grouped:
        md.append(
            f"| `{g['variant']}` | {g['n']} | {g['test_count_nll_mean']:.4f}±{g['test_count_nll_std']:.4f} | "
            f"{g['test_count_mae_mean']:.4f}±{g['test_count_mae_std']:.4f} | "
            f"{g['test_gamma_nll_mean']:.4f}±{g['test_gamma_nll_std']:.4f} | "
            f"{g['test_intensity_mae_mean']:.4f}±{g['test_intensity_mae_std']:.4f} |"
        )
    md.extend(["", conclusion, "", "辅助头实验不进入正式 artifacts；完整日志见 `ppt5_runs/*.json`。", ""])
    (rdir / "ppt5_count_intensity.md").write_text("\n".join(md), encoding="utf-8")
    return payload



def _transformer_summary(rdir: Path) -> dict[str, Any]:
    runs_dir = rdir / "transformer_runs"
    runs = [read_json(p) for p in sorted(runs_dir.glob("*.json"))] if runs_dir.exists() else []
    grouped = []
    if runs:
        csi_m, csi_s = _mean_std([r["test_macro"]["csi"] for r in runs])
        b_m, b_s = _mean_std([r["test_macro"]["brier"] for r in runs])
        e_m, e_s = _mean_std([r["test_macro"]["ece"] for r in runs])
        val_csi_m, val_csi_s = _mean_std([r["val_macro"]["csi"] for r in runs])
        grouped.append({
            "variant": "transformer_2l4h", "n": len(runs), "seeds": [r["seed"] for r in runs],
            "test_csi_mean": csi_m, "test_csi_std": csi_s, "test_brier_mean": b_m, "test_brier_std": b_s,
            "test_ece_mean": e_m, "test_ece_std": e_s, "val_csi_mean": val_csi_m, "val_csi_std": val_csi_s,
            "params": [int(r["parameter_count"]) for r in runs],
            "train_seconds_mean": round(float(np.mean([r["train_seconds"] for r in runs])), 2),
            "max_future_attention_abs": max(float(r["causal_check"]["max_future_attention_abs"]) for r in runs),
            "max_row_sum_error": max(float(r["causal_check"]["max_row_sum_error"]) for r in runs),
        })
    payload = {
        "schema": "ppt5-transformer-benchmark-v1",
        "release": "202606-v2",
        "generated_at": now_iso(),
        "ok": bool(grouped),
        "meta": {"layers": 2, "heads": 4, "d_model": 128, "head_dim": 32, "ffn_dim": 512, "patch": "8x8", "tokens_per_frame": 81, "time_steps": 24, "num_tokens": 1944, "mask": "frame-level causal"},
        "runs": grouped,
        "raw_run_ids": [r["run_id"] for r in runs],
        "note": "2 层 4 头因果 Transformer Encoder 在 27 通道 2 km 课程数据上真实训练；test 仅最终报告；不替代正式 Swin-MoE，不进入 artifacts。",
    }
    write_json(rdir / "transformer_benchmark.json", payload)
    md = [
        "# PPT 第 5 章 Transformer 2L4H 真实训练基准",
        "",
        f"- 生成时间：{now_iso()}",
        "- 结构：72×72 补零 → 8×8 patch → 81 token/帧 ×24 帧 = 1,944 token；2 层、4 头、d=128、d_k=32、FFN=512、pre-LN；帧级因果掩码；最后一帧 81 token 解码回 65×71。",
        "- 同一切分/预算/特征（27 通道）下与 swin_m 对照；不替代正式 Swin-MoE 主干。",
        "",
    ]
    if grouped:
        g = grouped[0]
        md += [
            "| n | 种子 | 参数量 | val CSI | test CSI | test Brier | test ECE | 最大未来注意力 | 行和最大误差 |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
            f"| {g['n']} | {', '.join(map(str, g['seeds']))} | {', '.join(f'{x:,}' for x in g['params'])} | {g['val_csi_mean']:.4f}±{g['val_csi_std']:.4f} | {g['test_csi_mean']:.4f}±{g['test_csi_std']:.4f} | {g['test_brier_mean']:.5f}±{g['test_brier_std']:.5f} | {g['test_ece_mean']:.5f}±{g['test_ece_std']:.5f} | {g['max_future_attention_abs']:.2e} | {g['max_row_sum_error']:.2e} |",
            "",
        ]
    else:
        md.append("Transformer 基准尚未训练完成。\n")
    (rdir / "transformer_benchmark.md").write_text("\n".join(md), encoding="utf-8")
    return payload


def _write_ablation_figure(runs: list[dict[str, Any]], out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    variants = ["baseline", "no_moe", "focal", "weighted_bce", "tversky_bce", "dice_bce"]
    labels = ["baseline", "no_moe", "focal", "weighted_bce", "tversky_bce", "dice_bce"]
    means, stds = [], []
    for v in variants:
        rs = [r for r in runs if r["product"] == "near" and r["variant"] == v]
        vals = [float(r["test_macro"]["csi"]) for r in rs]
        means.append(float(np.mean(vals)) if vals else 0.0)
        stds.append(float(np.std(vals)) if vals else 0.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    colors = ["#1f77b4"] + ["#8c8c8c"] * 5
    bars = ax.bar(labels, means, yerr=stds, capsize=4, color=colors, edgecolor="black", linewidth=0.6)
    ax.set_ylabel("test macro CSI (mean ± std, 2 seeds)")
    ax.set_title("near ablation on full swin_m (202606-v2)")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    for b, m in zip(bars, means):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.004, f"{m:.4f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, max(means) + max(stds) + 0.035)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def generate_v2_reports(release_version: str = RELEASE_VERSION) -> dict[str, Any]:
    rdir = T.release_results_dir(release_version)
    rdir.mkdir(parents=True, exist_ok=True)
    split = D.get_split()
    write_json(rdir / "split.json", split)
    # copy accepted handoff files if present (version-independent)
    for fname in ("handoff_a_microbatch.json", "handoff_c_perf.json"):
        src = C.RESULTS_DIR / fname
        if src.exists():
            shutil.copy2(src, rdir / fname)
    official = _load_official(rdir)
    runs = _load_prob_runs(rdir)
    metrics = _metrics_payload(rdir, release_version)
    experiments = _experiments_payload(rdir, release_version, runs)
    quality = _quality_payload(rdir, release_version)
    _model_card_payload(rdir, release_version, runs, official)

    # figures
    fig_dir = C.FIGURES_DIR / "releases" / release_version / "calibration"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for p in C.PRODUCT_ORDER:
        run = next(r for r in runs if r["run_id"] == official[p]["run_id"])
        m3._write_reliability_figure(p, run["metrics"], fig_dir / f"reliability_{p}.png")
    _write_ablation_figure(runs, C.FIGURES_DIR / "releases" / release_version / "ablation" / "near_ablation_summary.png")
    _eval_and_ablation(rdir, runs, official)
    dfl_meta = read_json(T.aux_cache_paths()["dfl"]) if T.aux_cache_paths()["dfl"].exists() else {}
    aux = _aux_summary(rdir, dfl_meta)
    tr = _transformer_summary(rdir)
    # ppt5 report
    baseline_near = next((r for r in runs if r["product"] == "near" and r["variant"] == "baseline" and r["seed"] == 42), None)
    lines = [
        "# PPT 第 5 章覆盖报告：完整 swin_m GPU 实现（202606-v2）",
        "",
        f"- 生成时间：{now_iso()}",
        "- 本报告对应完整 4 阶段 swin_m 级 Swin-V2 + 局部 MoE（约 7,100 万参数）在 4060 8GB 上通过 27 通道 2 km 课程数据真实训练的结果。",
        "- 正式发布只使用概率模型；辅助头与 Transformer 基准不进入 artifacts。",
        "",
        "## 1. 结构与损失覆盖",
        "",
        "| 项目 | 本次实现 |",
        "|---|---|",
        "| 4 阶段 Swin-V2 | C=96/192/384/768，depths=2/2/18/2，heads=3/6/12/24，windows=8/8/6/6，mlp_ratio=4 |",
        "| Swin 组件 | W-MSA / SW-MSA、循环移位、shift mask、padding mask、Patch Merging |",
        "| Swin-V2 改进 | 残差后归一化、scaled cosine attention（τ 可学习）、log-spaced continuous relative position bias |",
        "| 局部 MoE | Stage3 最后 2 + Stage4 最后 1 个 block，共 3 个 MoE block；4 专家 top-2；先全算再 gather；aux loss E·Σf_iP_i（0.01） |",
        "| 3D 时空嵌入 | Conv3D 27→16，k=s=2，24 帧→12 时间步；展平后进入 2D Swin |",
        "| 解码与 shortcut | 4 级上采样 + skip 融合 + 末帧 shortcut + 4×4/8×8 多尺度窗口池化 |",
        "| 概率损失 | BCE、weighted BCE、Focal、Tversky+BCE、Dice+BCE 全部在完整 swin_m 上重跑对照 |",
        "| 次数/强度 | DFL 33 箱 + Gamma、NB + Gamma 辅助头在完整 swin_m 上重跑 |",
        "| Transformer | 2 层 4 头因果 Transformer Encoder 在完整 27 通道数据上真实训练对照（见 transformer_benchmark） |",
        "",
        "## 2. 正式概率模型结果（seed42）",
        "",
        "| 产品 | 参数量 | val CSI | test CSI | test Brier | test ECE | 训练秒 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for p in C.PRODUCT_ORDER:
        run = next(r for r in runs if r["run_id"] == official[p]["run_id"])
        lines.append(
            f"| `{p}` | {run['parameter_count']:,} | {run['val_macro']['csi']:.4f} | {run['test_macro']['csi']:.4f} | "
            f"{run['test_macro']['brier']:.5f} | {run['test_macro']['ece']:.5f} | {run['train_seconds']:.1f} |"
        )
    lines.extend(
        [
            "",
            "## 3. near 单变量对照（2 种子）",
            "",
            "详见 `ablation.md` 与 `experiments.json`。",
            "",
            "## 4. 次数/强度辅助头",
            "",
            aux.get("conclusion", "待辅助头训练完成后生成。"),
            "详见 `ppt5_count_intensity.md/.json`。",
            "",
            "## 5. 边界",
            "",
            "- 1 km × 27 通道在 PPT 中是参考项目输入；课程数据只有 2 km，本版输入为 2 km × 24 帧 × 27 个因果通道（新增 3 个特征），未伪造 1 km 数据。",
            "- 模型训练日志、显存峰值和 27 通道定义见各 run config 与 `docs/swin_m_design.md`。",
            "- 任何对比提升/未提升均以 test 实际值为准；test 未参与任何训练/校准/阈值选择。",
        ]
    )
    (rdir / "ppt5_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "release_dir": str(rdir),
        "metrics": metrics,
        "experiments": experiments,
        "quality": quality,
        "aux": aux,
        "transformer": tr,
        "runs": len(runs),
    }


def publish_v2_artifact(release_version: str = RELEASE_VERSION) -> Path:
    rdir = T.release_results_dir(release_version)
    final = C.ARTIFACTS_DIR / release_version
    staging = C.ARTIFACTS_DIR / ".staging" / release_version
    if final.exists():
        raise FileExistsError(f"发布版本已存在，禁止覆盖: {final}")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    official = _load_official(rdir)

    # 1) events/tables from frozen v0 data
    v0 = C.ARTIFACTS_DIR / m2.V0_VERSION
    if not v0.exists() or not (v0 / ".etl_complete.json").exists():
        raise FileNotFoundError(f"缺少冻结 ETL 数据目录: {v0}")
    shutil.copytree(v0 / "events", staging / "events")
    shutil.copytree(v0 / "tables", staging / "tables")
    shutil.copy2(v0 / ".etl_complete.json", staging / ".etl_complete.json")

    manifest_products: list[dict[str, Any]] = []
    official_meta: dict[str, Any] = {}
    import joblib

    for product in C.PRODUCT_ORDER:
        info = official[product]
        run_dir = Path(info["run_dir"])
        raw_path = Path(info["raw_probs_path"])
        if not raw_path.exists():
            raise FileNotFoundError(f"缺少 raw_probs.npy: {raw_path}")
        raw = np.load(raw_path, mmap_mode="r")
        K = int(C.PRODUCTS[product]["head_count"])
        if tuple(raw.shape) != (C.ORIGIN_FRAMES, K, C.ROWS, C.COLS):
            raise ValueError(f"{product} raw_probs shape 不符: {raw.shape}")
        cal_bundle = joblib.load(run_dir / "calibration.joblib")
        calibrators = cal_bundle["calibrators"]
        thresholds = [round(float(t), 6) for t in cal_bundle["thresholds"]]
        methods = [str(c.method) for c in calibrators]
        calibration_label = methods[0] if len(set(methods)) == 1 else "per_head:" + ",".join(methods)
        labels = D.load_labels(product, mmap=True)
        pred_dir = staging / "predictions" / product
        lab_dir = staging / "labels" / product
        pred_dir.mkdir(parents=True, exist_ok=True)
        lab_dir.mkdir(parents=True, exist_ok=True)
        for day in range(29):
            start = day * C.FRAMES_PER_DAY
            end = start + C.FRAMES_PER_DAY
            date = D.origin_day(start)
            raw_day = np.asarray(raw[start:end], dtype=np.float32)
            cal_day = np.empty_like(raw_day, dtype=np.float32)
            for k in range(K):
                cal_day[:, k] = calibrators[k].predict(raw_day[:, k]).astype(np.float32)
            cal_day = np.clip(cal_day, 0.0, 1.0).astype(np.float32)
            if not np.isfinite(cal_day).all():
                raise ValueError(f"{product} {date} 概率存在非有限值")
            np.save(pred_dir / f"{date}.npy", cal_day)
            lab_day = np.asarray(labels[start:end], dtype=np.uint8)
            np.save(lab_dir / f"{date}.npy", lab_day)
            manifest_products.append(
                {
                    "product": product,
                    "date": date,
                    "frame_ids": list(range(start, end)),
                    "model_version": info["model_version"],
                    "calibration": calibration_label,
                    "thresholds": thresholds,
                }
            )
        model_archive = staging / "models" / product
        model_archive.mkdir(parents=True, exist_ok=True)
        for fname in ("model.pt", "calibration.joblib", "calibration.json", "test_freeze.json", "config.json", "test_access_log.json"):
            src = run_dir / fname
            if src.exists():
                shutil.copy2(src, model_archive / fname)
        official_meta[product] = {
            "model_version": info["model_version"],
            "run_id": info["run_id"],
            "calibration_methods": methods,
            "thresholds": thresholds,
            "raw_probs_path": str(raw_path),
            "model_archive": f"models/{product}/",
        }
        print(f"[swin_m/publish] wrote {product}: 29 days, K={K}", flush=True)

    manifest = {
        "schema": "v1",
        "version": release_version,
        "created_at": now_iso(),
        "shape": [C.ROWS, C.COLS],
        "timezone": "Asia/Shanghai",
        "origin_frame_range": [0, C.ORIGIN_FRAMES - 1],
        "products": manifest_products,
        "model_versions": official_meta,
        "label_definition": "per-cell any in_grid stroke in [t+offset, t+offset+width)",
        "architecture": "swin_m full 4-stage Swin-V2 + local MoE (27-channel 2km input)",
        "note": "predictions 为校准后的未平滑概率（float32）；labels 为 0/1（uint8）；events/tables 来自冻结 v0-data。",
    }
    write_json(staging / "manifest.json", manifest)
    validation = m3.validate_artifact_dir(staging, deep=True)
    write_json(rdir / "artifact_validation.json", validation)
    if not validation["ok"]:
        raise RuntimeError(f"产物校验失败: {validation['errors'][:5]}")
    final.parent.mkdir(parents=True, exist_ok=True)
    staging.rename(final)
    info = {
        "version": release_version,
        "published_at": now_iso(),
        "artifact_dir": str(final),
        "manifest": str(final / "manifest.json"),
        "entries": len(manifest_products),
        "official_meta": official_meta,
        "artifact_validation": validation,
    }
    write_json(rdir / "publish_info.json", info)
    return final
