"""PPT 第 5 章（P37–P38）次数/强度辅助头：DFL vs NB + Gamma 真实训练对照。

流程：
  1. 由原始落雷 CSV 重建每帧每格 sum|I| / sum log|I| 网格（与 15 min 次数场同口径，仅 in_grid=1）；
  2. 对 near 两个头（0–1 h：4 帧；0–3 h：12 帧）构造逐格次数 n、平均强度 mean|I|、平均 log 强度；
  3. DFL 33 箱条件均值 c_k 仅由 train 段统计；
  4. 同一 Swin+MoE 主干 + 同一个 Gamma 强度头 + 同一个概率头，只把次数头损失从 DFL 换成 NB：
       dfl_gamma: 概率 BCE + 0.2×DFL + 0.05×Gamma NLL + 0.02×平滑L1(n≥2) + 0.01×MoE aux
       nb_gamma : 概率 BCE + 0.2×NB   + 0.05×Gamma NLL + 0.02×平滑L1(n≥2) + 0.01×MoE aux
  5. 每个变体 2 个种子；val/test 均只做最终指标报告（无 test 调参）；结果写入 results/ppt5_runs/、
     results/ppt5_count_intensity.json/.md，并刷新 results/ppt5_report.md。

注意：辅助头实验不写入 artifacts/<version>/，不改变正式发布的概率模型/契约。
"""

from __future__ import annotations

import gc
import json
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from . import config as C
from . import data_prep as D
from . import losses as L
from . import ppt5
from .model import SwinMoE2km, SwinMoEConfig, build_model, compact_cpu_config
from .utils import now_iso, read_json, set_seed, write_json

AUX_RUNS_DIR = C.RESULTS_DIR / "ppt5_runs"
AUX_SUMMARY_JSON = C.RESULTS_DIR / "ppt5_count_intensity.json"
AUX_REPORT_MD = C.RESULTS_DIR / "ppt5_count_intensity.md"
DFL_BINS_JSON = C.RESULTS_DIR / "ppt5_dfl_bins.json"


# ---------------------------------------------------------------------------
# 原始强度网格与 near 窗口目标
# ---------------------------------------------------------------------------
def intensity_grids_path() -> Path:
    return C.PROCESSED_DIR / "ppt5_intensity_grids.npz"


def build_intensity_grids(force: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """从原始 CSV 重建 2880×65×71 的 sum|I| 与 sum log|I| 场（仅 in_grid=1）。"""
    path = intensity_grids_path()
    if path.exists() and not force:
        d = np.load(path, allow_pickle=False)
        return d["sum_abs_ka"], d["sum_log_abs_ka"]
    C.ensure_working_dirs()
    csv_path = C.RAW_DIR / C.LIGHTNING_FILE
    df = pd.read_csv(
        csv_path,
        usecols=["time", "row", "col", "in_grid", "current_ka"],
        parse_dates=["time"],
    )
    ig = df[df["in_grid"] == 1].copy()
    delta = (ig["time"] - D.ORIGIN) // D.FRAME_DELTA
    frames = delta.to_numpy(dtype=np.int64)
    rows = ig["row"].to_numpy(dtype=np.int64)
    cols = ig["col"].to_numpy(dtype=np.int64)
    abs_ka = np.abs(ig["current_ka"].to_numpy(dtype=np.float32))
    if frames.min() < 0 or frames.max() >= C.TOTAL_FRAMES:
        raise ValueError("落雷事件帧号越界")
    sum_abs = np.zeros((C.TOTAL_FRAMES, C.ROWS, C.COLS), dtype=np.float64)
    sum_log = np.zeros_like(sum_abs)
    np.add.at(sum_abs, (frames, rows, cols), abs_ka.astype(np.float64))
    log_ka = np.log(np.maximum(abs_ka, 1e-3)).astype(np.float64)
    np.add.at(sum_log, (frames, rows, cols), log_ka)
    np.savez_compressed(
        path,
        sum_abs_ka=sum_abs.astype(np.float32),
        sum_log_abs_ka=sum_log.astype(np.float32),
    )
    return sum_abs.astype(np.float32), sum_log.astype(np.float32)


class NearTargets:
    """near 双头次数/强度目标的累计和索引。"""

    def __init__(self) -> None:
        counts, _, _ = D.build_grid_fields()
        self.cum_counts = D._cumulative_counts(counts)  # int64 (2881,65,71)
        sum_abs, sum_log = build_intensity_grids()
        self.cum_abs = np.zeros((C.TOTAL_FRAMES + 1, C.ROWS, C.COLS), dtype=np.float64)
        np.cumsum(sum_abs.astype(np.float64), axis=0, out=self.cum_abs[1:])
        self.cum_log = np.zeros_like(self.cum_abs)
        np.cumsum(sum_log.astype(np.float64), axis=0, out=self.cum_log[1:])
        self.windows = [(int(o), int(w)) for o, w in C.PRODUCTS["near"]["windows"]]

    def stats_for(self, t: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_list: list[np.ndarray] = []
        mi_list: list[np.ndarray] = []
        ml_list: list[np.ndarray] = []
        for off, width in self.windows:
            a = t + off
            b = a + width
            c = self.cum_counts[b] - self.cum_counts[a]
            sa = self.cum_abs[b] - self.cum_abs[a]
            sl = self.cum_log[b] - self.cum_log[a]
            n = c.astype(np.int32)
            mi = np.divide(sa, c, out=np.zeros_like(sa, dtype=np.float64), where=c > 0).astype(np.float32)
            ml = np.divide(sl, c, out=np.zeros_like(sl, dtype=np.float64), where=c > 0).astype(np.float32)
            n_list.append(n)
            mi_list.append(mi)
            ml_list.append(ml)
        return np.stack(n_list), np.stack(mi_list), np.stack(ml_list)

    def train_counts_flat(self, train_frames: Sequence[int]) -> np.ndarray:
        idx = np.asarray(list(train_frames), dtype=np.int64)
        parts = []
        for off, width in self.windows:
            c = self.cum_counts[idx + off + width] - self.cum_counts[idx + off]
            parts.append(c.astype(np.int32).ravel())
        return np.concatenate(parts)


class AuxFrameDataset(Dataset):
    def __init__(
        self, resources: D.FeatureResources, targets: NearTargets, frame_ids: Sequence[int]
    ) -> None:
        self.resources = resources
        self.targets = targets
        self.frame_ids = [int(t) for t in frame_ids]

    def __len__(self) -> int:
        return len(self.frame_ids)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, ...]:
        t = self.frame_ids[idx]
        x = D.build_feature_sample(self.resources, t)
        y_prob = np.asarray(self.resources.labels[t], dtype=np.float32)
        n, mi, ml = self.targets.stats_for(t)
        return (
            torch.from_numpy(x),
            torch.from_numpy(y_prob.copy()),
            torch.from_numpy(n.astype(np.float32)),
            torch.from_numpy(mi),
            torch.from_numpy(ml),
        )


# ---------------------------------------------------------------------------
# 训练配置与模型
# ---------------------------------------------------------------------------
@dataclass
class AuxTrainSpec:
    variant: str = "dfl_gamma"  # dfl_gamma | nb_gamma
    product: str = "near"
    seed: int = 42
    epochs: int = 1
    max_steps_per_epoch: int = 956
    batch_size: int = 2
    lr: float = 1e-3
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    moe_aux_weight: float = 0.01
    count_weight: float = 0.2
    gamma_weight: float = 0.05
    gamma_aux_weight: float = 0.02
    device: str = "auto"

    @property
    def run_id(self) -> str:
        return f"{self.product}__{self.variant}__seed{self.seed}"


def _resolve_device(value: str = "auto") -> str:
    v = (value or "auto").strip().lower()
    if v == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if v.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("请求 CUDA 但当前环境不可用")
    if v not in ("cpu",) and not v.startswith("cuda"):
        raise ValueError(f"未知设备: {value}")
    return v


def aux_model_config(variant: str) -> SwinMoEConfig:
    if variant not in ("dfl_gamma", "nb_gamma"):
        raise ValueError(f"未知辅助头变体: {variant}")
    return replace(compact_cpu_config(), name=f"compact_cpu_{variant}", aux_task=variant)


def aux_loss_terms(
    variant: str,
    aux_out: torch.Tensor,
    counts: torch.Tensor,
    mean_i: torch.Tensor,
    mean_log: torch.Tensor,
    edges: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """返回 (count_loss, gamma_nll, gamma_smooth_l1_raw)；不含权重。"""
    if variant == "dfl_gamma":
        bin_logits = aux_out[:, :, :33].permute(0, 1, 3, 4, 2)  # [B,K,H,W,33]
        count_loss = L.dfl_loss_from_logits(bin_logits, counts, edges)
        gamma_mu_logits = aux_out[:, :, 33]
        gamma_k_logits = aux_out[:, :, 34]
    elif variant == "nb_gamma":
        mu_logits = aux_out[:, :, 0]
        alpha_logits = aux_out[:, :, 1]
        count_loss = L.nb_nll_from_logits(counts, mu_logits, alpha_logits)
        gamma_mu_logits = aux_out[:, :, 2]
        gamma_k_logits = aux_out[:, :, 3]
    else:
        raise ValueError(f"未知辅助头变体: {variant}")
    gamma_nll = L.gamma_nll_from_logits(counts, mean_i, mean_log, gamma_mu_logits, gamma_k_logits)
    gamma_l1 = L.gamma_intensity_smooth_l1(counts, mean_i, gamma_mu_logits, weight=1.0, beta=1.0)
    return count_loss, gamma_nll, gamma_l1


@torch.no_grad()
def evaluate_aux(
    model: SwinMoE2km,
    resources: D.FeatureResources,
    targets: NearTargets,
    frame_ids: Sequence[int],
    *,
    variant: str,
    edges: np.ndarray,
    centers: np.ndarray,
    batch_size: int = 2,
    device: str = "cpu",
) -> dict[str, Any]:
    model.eval()
    ds = AuxFrameDataset(resources, targets, frame_ids)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    count_nll_sum = 0.0
    gamma_nll_sum = 0.0
    count_abs_sum = 0.0
    intensity_abs_sum = 0.0
    n_cells = 0
    n_nonzero = 0
    prob_bce_sum = 0.0
    n_frames = 0
    for x, y_prob, counts, mean_i, mean_log in loader:
        x = x.to(device)
        y_prob = y_prob.to(device).float()
        counts = counts.to(device).float()
        mean_i = mean_i.to(device)
        mean_log = mean_log.to(device)
        logits, _moe_aux, aux_out = model.forward_with_aux(x)
        prob_bce_sum += float(F.binary_cross_entropy_with_logits(logits, y_prob)) * counts.shape[0]
        n_frames += counts.shape[0]
        if variant == "dfl_gamma":
            bin_logits = aux_out[:, :, :33].permute(0, 1, 3, 4, 2)
            count_nll_sum += float(L.dfl_loss_from_logits(bin_logits, counts, edges)) * counts.numel()
            pred_count = L.dfl_expected_count(bin_logits, centers)
            gamma_mu_logits = aux_out[:, :, 33]
            gamma_k_logits = aux_out[:, :, 34]
        else:
            mu_logits = aux_out[:, :, 0]
            alpha_logits = aux_out[:, :, 1]
            mu = F.softplus(mu_logits) + 1e-6
            alpha = F.softplus(alpha_logits) + 1e-4
            count_nll_sum += float(L.nb_nll_with_params(counts, mu, alpha).sum())
            pred_count = mu
            gamma_mu_logits = aux_out[:, :, 2]
            gamma_k_logits = aux_out[:, :, 3]
        mu_i = F.softplus(gamma_mu_logits) + 1e-4
        k = F.softplus(gamma_k_logits) + 1e-4
        gamma_per_cell = L.gamma_nll_sufficient(counts, mean_i, mean_log, mu_i, k)
        mask = counts > 0
        gamma_nll_sum += float(gamma_per_cell.sum())
        n_nonzero += int(mask.sum())
        count_abs_sum += float((pred_count - counts).abs().sum())
        n_cells += int(counts.numel())
        intensity_abs_sum += float((mu_i[mask] - mean_i[mask]).abs().sum())
    return {
        "frames": int(len(frame_ids)),
        "cells": int(n_cells),
        "nonzero_cells": int(n_nonzero),
        "prob_bce_mean": round(prob_bce_sum / max(1, n_frames), 6),
        "count_nll": round(count_nll_sum / max(1, n_cells), 6),
        "count_mae": round(count_abs_sum / max(1, n_cells), 6),
        "gamma_nll": round(gamma_nll_sum / max(1, n_nonzero), 6),
        "intensity_mae": round(intensity_abs_sum / max(1, n_nonzero), 6),
    }


def train_aux_run(
    spec: AuxTrainSpec,
    resources: D.FeatureResources,
    targets: NearTargets,
    dfl_meta: dict[str, Any],
    *,
    force: bool = False,
) -> dict[str, Any]:
    AUX_RUNS_DIR.mkdir(parents=True, exist_ok=True)
    result_path = AUX_RUNS_DIR / f"{spec.run_id}.json"
    if result_path.exists() and not force:
        return read_json(result_path)
    run_dir = C.PROCESSED_DIR / "ppt5_runs" / spec.run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    set_seed(spec.seed)
    device = _resolve_device(spec.device)
    cfg = aux_model_config(spec.variant)
    model = build_model("near", cfg).to(device)
    parameter_count = model.parameter_count()
    edges = dfl_meta["edges"]
    centers = dfl_meta["centers"]

    split = D.get_split()
    train_frames = [int(t) for t in split["train"]]
    val_frames = [int(t) for t in split["val"]]
    test_frames = [int(t) for t in split["test"]]

    ds = AuxFrameDataset(resources, targets, train_frames)
    generator = torch.Generator()
    generator.manual_seed(spec.seed)
    loader = DataLoader(
        ds, batch_size=spec.batch_size, shuffle=True, num_workers=0, generator=generator, drop_last=False
    )
    steps_per_epoch = min(spec.max_steps_per_epoch, len(loader)) if spec.max_steps_per_epoch > 0 else len(loader)
    total_steps = max(1, steps_per_epoch * spec.epochs)
    opt = torch.optim.AdamW(model.parameters(), lr=spec.lr, weight_decay=spec.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=spec.lr * 0.05)

    history: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    global_step = 0
    for epoch in range(spec.epochs):
        model.train()
        run_total = run_prob = run_count = run_gamma = run_l1 = run_moe = 0.0
        counted = 0
        for step, (x, y_prob, counts, mean_i, mean_log) in enumerate(loader):
            if step >= steps_per_epoch:
                break
            x = x.to(device)
            y_prob = y_prob.to(device).float()
            counts = counts.to(device).float()
            mean_i = mean_i.to(device)
            mean_log = mean_log.to(device)
            logits, moe_aux, aux_out = model.forward_with_aux(x)
            prob_loss = F.binary_cross_entropy_with_logits(logits, y_prob)
            count_loss, gamma_nll, gamma_l1 = aux_loss_terms(
                spec.variant, aux_out, counts, mean_i, mean_log, edges
            )
            loss = (
                prob_loss
                + spec.count_weight * count_loss
                + spec.gamma_weight * gamma_nll
                + spec.gamma_aux_weight * gamma_l1
                + spec.moe_aux_weight * moe_aux
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), spec.grad_clip)
            opt.step()
            sched.step()
            global_step += 1
            counted += 1
            run_total += float(loss.detach())
            run_prob += float(prob_loss.detach())
            run_count += float(count_loss.detach())
            run_gamma += float(gamma_nll.detach())
            run_l1 += float(gamma_l1.detach())
            run_moe += float(moe_aux.detach())
        history.append(
            {
                "epoch": epoch + 1,
                "steps": counted,
                "loss_mean": round(run_total / max(1, counted), 6),
                "prob_bce_mean": round(run_prob / max(1, counted), 6),
                "count_loss_mean": round(run_count / max(1, counted), 6),
                "gamma_nll_mean": round(run_gamma / max(1, counted), 6),
                "gamma_l1_mean": round(run_l1 / max(1, counted), 6),
                "moe_aux_mean": round(run_moe / max(1, counted), 6),
                "elapsed_sec": round(time.perf_counter() - t0, 3),
            }
        )
    train_seconds = round(time.perf_counter() - t0, 3)

    torch.save(
        {
            "state_dict": model.state_dict(),
            "model_config": cfg.to_dict(),
            "product": "near",
            "run_id": spec.run_id,
            "aux_task": spec.variant,
        },
        run_dir / "model.pt",
    )
    t_inf = time.perf_counter()
    val_metrics = evaluate_aux(
        model, resources, targets, val_frames, variant=spec.variant, edges=edges, centers=centers,
        batch_size=spec.batch_size, device=device,
    )
    test_metrics = evaluate_aux(
        model, resources, targets, test_frames, variant=spec.variant, edges=edges, centers=centers,
        batch_size=spec.batch_size, device=device,
    )
    inf_ms = round((time.perf_counter() - t_inf) / max(1, len(val_frames) + len(test_frames)) * 1000.0, 3)

    summary: dict[str, Any] = {
        "run_id": spec.run_id,
        "product": "near",
        "variant": spec.variant,
        "changed_variable": {
            "dfl_gamma": "次数头：33 箱 DFL（Distribution Focal Loss）",
            "nb_gamma": "次数头：Negative Binomial NLL（mu, alpha）",
        }[spec.variant],
        "seed": spec.seed,
        "device": device,
        "precision": "fp32",
        "num_workers": 0,
        "parameter_count": parameter_count,
        "model_config": cfg.to_dict(),
        "batch_size": spec.batch_size,
        "learning_rate": spec.lr,
        "weight_decay": spec.weight_decay,
        "epochs": spec.epochs,
        "steps": global_step,
        "steps_per_epoch": steps_per_epoch,
        "max_steps_per_epoch": spec.max_steps_per_epoch,
        "loss_weights": {
            "prob_bce": 1.0,
            "count": spec.count_weight,
            "gamma_nll": spec.gamma_weight,
            "gamma_smooth_l1": spec.gamma_aux_weight,
            "moe_aux": spec.moe_aux_weight,
        },
        "dfl_bins": int(len(edges) - 1),
        "history": history,
        "train_seconds": train_seconds,
        "inference_ms_per_frame": inf_ms,
        "val": val_metrics,
        "test": test_metrics,
        "run_dir": str(run_dir),
        "generated_at": now_iso(),
        "note": "辅助头单变量对照；test 只在训练结束后做最终报告，不用于调参；不写入正式 artifacts。",
    }
    write_json(result_path, summary)
    return summary


def spec_list(
    *,
    max_steps: int = 956,
    batch_size: int = 2,
    lr: float = 1e-3,
    seeds: Sequence[int] = C.SEEDS,
    device: str = "auto",
    variants: Sequence[str] | None = None,
) -> list[AuxTrainSpec]:
    variants = list(variants) if variants else ["dfl_gamma", "nb_gamma"]
    specs: list[AuxTrainSpec] = []
    for variant in variants:
        for seed in seeds:
            specs.append(
                AuxTrainSpec(
                    variant=variant,
                    seed=int(seed),
                    max_steps_per_epoch=max_steps,
                    batch_size=batch_size,
                    lr=lr,
                    device=device,
                )
            )
    return specs


def run_aux_suite(
    specs: Sequence[AuxTrainSpec],
    *,
    force: bool = False,
    thread_count: int = 8,
) -> list[dict[str, Any]]:
    torch.set_num_threads(max(1, int(thread_count)))
    split = D.get_split()
    resources = D.make_resources("near")
    targets = NearTargets()
    train_counts = targets.train_counts_flat(split["train"])
    edges = L.make_dfl_edges()
    bin_info = L.compute_dfl_centers(train_counts, edges)
    centers = bin_info["centers"]
    dfl_meta = {
        "edges": edges.tolist(),
        "centers": centers.tolist(),
        "fallback_centers": bin_info["fallback_centers"].tolist(),
        "bin_train_counts": [int(v) for v in bin_info["bin_train_counts"]],
        "empty_bins": int(bin_info["empty_bins"]),
        "max_train_value": float(bin_info["max_train_value"]),
        "clipped_fraction": float(bin_info["clipped_fraction"]),
        "max_edge": float(edges[-1]),
        "n_bins": int(len(edges) - 1),
    }
    write_json(
        DFL_BINS_JSON,
        {
            "generated_at": now_iso(),
            "note": "DFL 33 箱：0 单独一箱；1..10 各一箱；10.5..400 共 22 个对数间隔箱；c_k 为 train 段落雷次数的箱内条件均值（空箱回退默认中心）。",
            "fit_split": "train",
            **dfl_meta,
        },
    )
    total_cells = int(train_counts.size)
    meta = {
        "fit_split": "train",
        "train_frames": len(split["train"]),
        "train_cells_heads": total_cells,
        "max_train_count": int(train_counts.max()),
        "frac_n_ge_1": round(float((train_counts >= 1).mean()), 6),
        "frac_n_ge_2": round(float((train_counts >= 2).mean()), 6),
        "dfl_empty_bins": int(bin_info["empty_bins"]),
        "count_weight": specs[0].count_weight if specs else 0.2,
        "gamma_weight": specs[0].gamma_weight if specs else 0.05,
        "gamma_aux_weight": specs[0].gamma_aux_weight if specs else 0.02,
        "moe_aux_weight": specs[0].moe_aux_weight if specs else 0.01,
        "max_edge": float(edges[-1]),
        "clipped_fraction": float(bin_info["clipped_fraction"]),
    }
    print(
        f"[B/PPT5-AUX] targets ready: train max count={meta['max_train_count']} "
        f"n>=1={meta['frac_n_ge_1']} n>=2={meta['frac_n_ge_2']} dfl_empty_bins={meta['dfl_empty_bins']}",
        flush=True,
    )

    dfl_meta_runtime = {"edges": edges, "centers": centers}
    results: list[dict[str, Any]] = []
    for idx, spec in enumerate(specs, start=1):
        print(
            f"[B/PPT5-AUX] ({idx}/{len(specs)}) {spec.run_id} steps={spec.max_steps_per_epoch} batch={spec.batch_size}",
            flush=True,
        )
        result = train_aux_run(spec, resources, targets, dfl_meta_runtime, force=force)
        print(
            f"[B/PPT5-AUX] done {spec.run_id}: test count_nll={result['test']['count_nll']:.4f} "
            f"count_mae={result['test']['count_mae']:.4f} gamma_nll={result['test']['gamma_nll']:.4f} "
            f"gamma_mae={result['test']['intensity_mae']:.4f} train={result['train_seconds']}s",
            flush=True,
        )
        results.append(result)
    del resources, targets
    gc.collect()
    write_aux_summary(meta)
    return results


def write_aux_summary(meta: dict[str, Any] | None = None) -> dict[str, Any]:
    """汇总 results/ppt5_runs/*.json -> ppt5_count_intensity.json/.md，并刷新 ppt5_report.md。"""
    runs: list[dict[str, Any]] = []
    if AUX_RUNS_DIR.exists():
        for p in sorted(AUX_RUNS_DIR.glob("*.json")):
            try:
                runs.append(read_json(p))
            except Exception:
                continue
    if meta is None:
        meta = {}
        if DFL_BINS_JSON.exists():
            b = read_json(DFL_BINS_JSON)
            meta = {
                "fit_split": "train",
                "dfl_empty_bins": b.get("empty_bins"),
                "max_train_count": b.get("max_train_value"),
                "max_edge": b.get("max_edge"),
            }
    grouped: list[dict[str, Any]] = []
    conclusions: list[str] = []
    for variant in ("dfl_gamma", "nb_gamma"):
        rs = [r for r in runs if r.get("variant") == variant]
        if not rs:
            continue

        def _vals(split: str, key: str) -> list[float]:
            return [float(r[split][key]) for r in rs]

        def _stat(split: str, key: str) -> tuple[float, float]:
            v = _vals(split, key)
            return float(np.mean(v)), float(np.std(v))

        c_nll_m, c_nll_s = _stat("test", "count_nll")
        c_mae_m, c_mae_s = _stat("test", "count_mae")
        g_nll_m, g_nll_s = _stat("test", "gamma_nll")
        g_mae_m, g_mae_s = _stat("test", "intensity_mae")
        v_c_nll_m, _ = _stat("val", "count_nll")
        grouped.append(
            {
                "variant": variant,
                "n": len(rs),
                "seeds": [r["seed"] for r in rs],
                "test_count_nll_mean": round(c_nll_m, 4),
                "test_count_nll_std": round(c_nll_s, 4),
                "test_count_mae_mean": round(c_mae_m, 4),
                "test_count_mae_std": round(c_mae_s, 4),
                "test_gamma_nll_mean": round(g_nll_m, 4),
                "test_gamma_nll_std": round(g_nll_s, 4),
                "test_intensity_mae_mean": round(g_mae_m, 4),
                "test_intensity_mae_std": round(g_mae_s, 4),
                "val_count_nll_mean": round(v_c_nll_m, 4),
                "params": [int(r["parameter_count"]) for r in rs],
                "train_seconds_mean": round(float(np.mean([r["train_seconds"] for r in rs])), 2),
            }
        )
    if len(grouped) == 2:
        d, n = grouped[0], grouped[1]
        conclusions.append(
            f"test 次数 NLL：DFL {d['test_count_nll_mean']:.4f}±{d['test_count_nll_std']:.4f}，"
            f"NB {n['test_count_nll_mean']:.4f}±{n['test_count_nll_std']:.4f}；"
            f"次数 MAE：DFL {d['test_count_mae_mean']:.4f}±{d['test_count_mae_std']:.4f}，"
            f"NB {n['test_count_mae_mean']:.4f}±{n['test_count_mae_std']:.4f}。"
        )
    payload = {
        "schema": "ppt5-count-intensity-v1",
        "generated_at": now_iso(),
        "ok": bool(grouped),
        "meta": meta,
        "runs": grouped,
        "raw_run_ids": [r["run_id"] for r in runs],
        "conclusion": " ".join(conclusions),
        "note": "同主干、同数据、同切分、同预算；仅次数头损失不同（DFL vs NB）；Gamma 强度头与目标相同。test 只做最终报告。",
    }
    write_json(AUX_SUMMARY_JSON, payload)

    md = [
        "# PPT 第 5 章 次数/强度辅助头对照（DFL vs NB + Gamma，B / M3）",
        "",
        f"- 生成时间：{now_iso()}",
        f"- 目标：near 双头（0–1 h 4 帧窗口；0–3 h 12 帧窗口），原始 CSV 逐格统计 `in_grid=1` 落雷次数 n、平均强度 mean|I|、平均 log 强度 meanlog|I|。",
        f"- 训练集统计：最大窗口次数 {meta.get('max_train_count')}；n≥1 比例 {meta.get('frac_n_ge_1', 'NA')}；n≥2 比例 {meta.get('frac_n_ge_2', 'NA')}；DFL 33 箱空箱数 {meta.get('dfl_empty_bins', 'NA')}。",
        f"- 损失权重：概率 BCE 1.0 + 次数损失 {meta.get('count_weight', 0.2)} + Gamma NLL {meta.get('gamma_weight', 0.05)} + 平滑 L1(n≥2) {meta.get('gamma_aux_weight', 0.02)} + MoE aux 0.01。",
        "- 单变量：`dfl_gamma` 次数头用 33 箱 DFL；`nb_gamma` 次数头用 NB(mu, alpha) NLL；其余全部相同。",
        "",
        "| 变体 | 种子 (n) | test 次数 NLL mean±std | test 次数 MAE mean±std | test Gamma NLL mean±std | test 强度 MAE mean±std | val 次数 NLL | 参数量 | 训练秒 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in grouped:
        md.append(
            f"| `{r['variant']}` | {', '.join(map(str, r['seeds']))} ({r['n']}) | "
            f"{r['test_count_nll_mean']:.4f} ± {r['test_count_nll_std']:.4f} | "
            f"{r['test_count_mae_mean']:.4f} ± {r['test_count_mae_std']:.4f} | "
            f"{r['test_gamma_nll_mean']:.4f} ± {r['test_gamma_nll_std']:.4f} | "
            f"{r['test_intensity_mae_mean']:.4f} ± {r['test_intensity_mae_std']:.4f} | "
            f"{r['val_count_nll_mean']:.4f} | {r['params'][0]:,} | {r['train_seconds_mean']} |"
        )
    md += [
        "",
        f"- 结论（如实）：{payload['conclusion'] or '尚无足够 run。'} 辅助头仅用于覆盖 PPT P37–P38，不进入正式发布。",
        "- 复现：`python scripts/05_train_ppt5_aux.py --steps 956 --seeds 42 2026`。",
        "",
    ]
    AUX_REPORT_MD.write_text("\n".join(md), encoding="utf-8")
    try:
        ppt5.write_ppt5_report()
    except Exception:
        pass
    return payload
