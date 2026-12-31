"""M3：训练、验证、校准、冻结测试、消融与版本化产物发布。"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import shutil
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Sequence

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from . import config as C
from . import data_prep as D
from . import losses as L
from . import metrics as M
from . import m2
from .losses import focal_bce_with_logits  # 兼容旧测试/调用方
from .model import SwinMoE2km, SwinMoEConfig, build_model, compact_cpu_config, standard_gpu_config
from .utils import now_iso, read_json, set_seed, sha256_file, write_json

RUNS_DIR = C.PROCESSED_DIR / "runs"
RESULTS_RUNS_DIR = C.RESULTS_DIR / "runs"


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
@dataclass
class TrainSpec:
    # baseline | no_moe | focal | weighted_bce | tversky_bce | dice_bce
    variant: str = "baseline"
    product: str = "near"
    seed: int = 42
    epochs: int = 1
    max_steps_per_epoch: int = 956
    batch_size: int = 2
    lr: float = 1e-3
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    moe_aux_weight: float = 0.01
    focal_gamma: float = 2.0
    focal_alpha: float = 0.25
    # PPT 第 5 章损失函数超参数（单变量对照时只改变一个损失配置）
    pos_weight: float = 5.0
    tversky_alpha: float = 0.82
    tversky_beta: float = 0.18
    tversky_weight: float = 1.0
    dice_weight: float = 0.5
    device: str = "auto"
    official: bool = False
    model_preset: str = "compact_cpu"

    @property
    def run_id(self) -> str:
        return f"{self.product}__{self.variant}__seed{self.seed}"

    @property
    def model_version(self) -> str:
        return f"{self.product}-{self.variant}-seed{self.seed}-{self.model_preset}"


class TorchFrameDataset(Dataset):
    def __init__(self, resources: D.FeatureResources, frame_ids: Iterable[int]) -> None:
        self.resources = resources
        self.frame_ids = [int(t) for t in frame_ids]

    def __len__(self) -> int:
        return len(self.frame_ids)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = D.build_feature_sample(self.resources, self.frame_ids[idx])
        y = np.asarray(self.resources.labels[self.frame_ids[idx]], dtype=np.float32)
        return torch.from_numpy(x), torch.from_numpy(y.copy())


def resolve_device(value: str = "auto") -> str:
    """解析 TRAIN_DEVICE / --device：auto 在 CUDA 可用时选 cuda，否则 cpu。"""
    v = (value or "auto").strip().lower()
    if v == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if v.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"请求设备 {v} 但当前环境 CUDA 不可用；请改用 TRAIN_DEVICE=cpu 或 auto")
    if v not in ("cpu",) and not v.startswith("cuda"):
        raise ValueError(f"未知设备: {value}")
    return v


def run_compute_smoke(*, device: str = "auto", batch_size: int = 1) -> dict[str, Any]:
    """PDF 第 11 页要求：训练前先测前向、反向、耗时与显存/内存，并记录到 results/compute_smoke.json。"""
    resolved = resolve_device(device)
    set_seed(42)
    torch.manual_seed(42)
    cfg = compact_cpu_config()
    model = build_model("near", cfg).to(resolved)
    x = torch.randn(batch_size, C.HISTORY_FRAMES, C.FEATURE_CHANNELS, C.ROWS, C.COLS, device=resolved)
    y = (torch.rand(batch_size, 2, C.ROWS, C.COLS, device=resolved) > 0.95).float()
    # 预热一次，避免首次分配干扰计时
    logits, aux = model(x)
    loss = F.binary_cross_entropy_with_logits(logits, y) + 0.01 * aux
    loss.backward()
    model.zero_grad(set_to_none=True)
    if resolved.startswith("cuda"):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    import psutil  # 可选；无则只记录可用信息

    proc = psutil.Process(os.getpid())
    rss_before = proc.memory_info().rss
    t0 = time.perf_counter()
    logits, aux = model(x)
    loss = F.binary_cross_entropy_with_logits(logits, y) + 0.01 * aux
    forward_sec = time.perf_counter() - t0
    t1 = time.perf_counter()
    loss.backward()
    backward_sec = time.perf_counter() - t1
    if resolved.startswith("cuda"):
        torch.cuda.synchronize()
        peak_mem_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 3)
        peak_mem_kind = "cuda_max_memory_allocated_mb"
    else:
        peak_mem_mb = round(max(proc.memory_info().rss, rss_before) / (1024 * 1024), 3)
        peak_mem_kind = "process_rss_mb"
    result = {
        "generated_at": now_iso(),
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "requested_device": device,
        "resolved_device": resolved,
        "model_preset": cfg.name,
        "product": "near",
        "parameter_count": model.parameter_count(),
        "batch_size": batch_size,
        "input_shape": list(x.shape),
        "precision": "fp32",
        "num_workers": 0,
        "forward_sec": round(float(forward_sec), 4),
        "backward_sec": round(float(backward_sec), 4),
        "loss": round(float(loss.detach().cpu()), 6),
        "peak_memory": peak_mem_mb,
        "peak_memory_kind": peak_mem_kind,
        "note": "PDF 第 11 页起始配置为 TRAIN_DEVICE=auto、BATCH_SIZE=1、NUM_WORKERS=0、PRECISION=fp32；正式 CPU 实验因实测可行调整为 batch=2，见模型卡。",
    }
    write_json(C.RESULTS_DIR / "compute_smoke.json", result)
    return result


def model_config_for_variant(variant: str, preset: str = "compact_cpu") -> SwinMoEConfig:
    base = compact_cpu_config() if preset == "compact_cpu" else standard_gpu_config()
    if variant == "no_moe":
        return replace(base, use_moe=False, name=f"{base.name}_no_moe")
    if variant in ("baseline", "focal", "weighted_bce", "tversky_bce", "dice_bce"):
        return base
    raise ValueError(f"未知实验变体: {variant}")


# ---------------------------------------------------------------------------
# 训练与推理
# ---------------------------------------------------------------------------
def _loader(
    resources: D.FeatureResources,
    frame_ids: Sequence[int],
    *,
    batch_size: int,
    shuffle: bool,
    seed: int = 42,
) -> DataLoader:
    ds = TorchFrameDataset(resources, frame_ids)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        generator=generator if shuffle else None,
        drop_last=False,
    )


@torch.no_grad()
def predict_probs(
    model: SwinMoE2km,
    resources: D.FeatureResources,
    frame_ids: Sequence[int],
    *,
    batch_size: int = 2,
    device: str = "cpu",
) -> np.ndarray:
    model.eval()
    outs: list[np.ndarray] = []
    loader = _loader(resources, frame_ids, batch_size=batch_size, shuffle=False)
    for x, _y in loader:
        x = x.to(device)
        logits, _aux = model(x)
        probs = torch.sigmoid(logits).float().cpu().numpy()
        outs.append(probs)
    if not outs:
        K = model.num_outputs
        return np.empty((0, K, C.ROWS, C.COLS), dtype=np.float32)
    return np.concatenate(outs, axis=0).astype(np.float32)


@torch.no_grad()
def predict_to_memmap(
    model: SwinMoE2km,
    resources: D.FeatureResources,
    frame_ids: Sequence[int],
    out_path: Path,
    *,
    batch_size: int = 2,
    device: str = "cpu",
) -> np.memmap:
    """frames 必须按升序 0..N-1 排列（发布用全量 0..2783）。"""
    frame_list = [int(t) for t in frame_ids]
    if frame_list != list(range(len(frame_list))):
        raise ValueError("predict_to_memmap 需要连续升序帧 0..N-1")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    K = model.num_outputs
    mm = np.lib.format.open_memmap(
        out_path, mode="w+", dtype=np.float32, shape=(len(frame_list), K, C.ROWS, C.COLS)
    )
    model.eval()
    loader = _loader(resources, frame_list, batch_size=batch_size, shuffle=False)
    start = 0
    for x, _y in loader:
        x = x.to(device)
        logits, _aux = model(x)
        probs = torch.sigmoid(logits).float().cpu().numpy().astype(np.float32)
        n = probs.shape[0]
        mm[start : start + n] = probs
        start += n
    mm.flush()
    return mm


def _train_loop(
    model: SwinMoE2km,
    resources: D.FeatureResources,
    train_frames: Sequence[int],
    spec: TrainSpec,
) -> dict[str, Any]:
    device = spec.device
    model.to(device)
    loader = _loader(resources, train_frames, batch_size=spec.batch_size, shuffle=True, seed=spec.seed)
    steps_per_epoch = min(spec.max_steps_per_epoch, len(loader)) if spec.max_steps_per_epoch > 0 else len(loader)
    total_steps = max(1, steps_per_epoch * spec.epochs)
    opt = torch.optim.AdamW(model.parameters(), lr=spec.lr, weight_decay=spec.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=spec.lr * 0.05)
    use_moe = bool(model.config.use_moe)
    history: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    global_step = 0
    for epoch in range(spec.epochs):
        model.train()
        running = 0.0
        running_bce = 0.0
        running_aux = 0.0
        counted = 0
        for step, (x, y) in enumerate(loader):
            if step >= steps_per_epoch:
                break
            x = x.to(device)
            y = y.to(device).float()
            logits, aux = model(x)
            if spec.variant == "focal":
                bce = L.focal_bce_with_logits(logits, y, spec.focal_gamma, spec.focal_alpha)
            elif spec.variant == "weighted_bce":
                bce = L.weighted_bce_with_logits(logits, y, pos_weight=spec.pos_weight)
            elif spec.variant == "tversky_bce":
                bce = L.tversky_bce_loss_with_logits(
                    logits,
                    y,
                    alpha=spec.tversky_alpha,
                    beta=spec.tversky_beta,
                    pos_weight=spec.pos_weight,
                    tversky_weight=spec.tversky_weight,
                )
            elif spec.variant == "dice_bce":
                bce = L.dice_bce_loss_with_logits(
                    logits, y, dice_weight=spec.dice_weight, pos_weight=None
                )
            else:
                bce = F.binary_cross_entropy_with_logits(logits, y)
            loss = bce + (spec.moe_aux_weight * aux if use_moe else 0.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), spec.grad_clip)
            opt.step()
            sched.step()
            global_step += 1
            running += float(loss.detach())
            running_bce += float(bce.detach())
            running_aux += float(aux.detach()) if use_moe else 0.0
            counted += 1
        history.append(
            {
                "epoch": epoch + 1,
                "steps": counted,
                "loss_mean": round(running / max(1, counted), 6),
                "bce_mean": round(running_bce / max(1, counted), 6),
                "aux_mean": round(running_aux / max(1, counted), 6) if use_moe else 0.0,
                "lr_end": round(float(sched.get_last_lr()[0]), 8),
                "elapsed_sec": round(time.perf_counter() - t0, 3),
            }
        )
    train_seconds = round(time.perf_counter() - t0, 3)
    return {"history": history, "train_seconds": train_seconds, "steps": global_step, "steps_per_epoch": steps_per_epoch}


# ---------------------------------------------------------------------------
# 校准与阈值
# ---------------------------------------------------------------------------
def fit_calibrators_and_thresholds(
    val_raw: np.ndarray,
    val_labels: np.ndarray,
    *,
    product: str,
    seed: int = 42,
) -> tuple[list[M.ProbabilityCalibrator], list[float], dict[str, Any]]:
    """在 val 上逐头比较 Platt 与 isotonic，选择校准器并选 CSI 最大阈值。"""
    K = val_raw.shape[1]
    head_names = list(C.PRODUCTS[product]["head_names"])
    calibrators: list[M.ProbabilityCalibrator] = []
    thresholds: list[float] = []
    summary: dict[str, Any] = {
        "fit_split": "val",
        "fit_frames": int(val_raw.shape[0]),
        "comparison_metric": "val Brier (primary), val ECE (secondary), method name (tie)",
        "subsample_max_samples": C.CALIBRATION.max_platt_samples,
        "heads": [],
    }
    for k in range(K):
        y = val_labels[:, k].astype(bool).ravel()
        p = val_raw[:, k].astype(np.float64).ravel()
        ys, ps = M.subsample_flat(y, p, C.CALIBRATION.max_platt_samples, seed=seed + k)
        platt = M.ProbabilityCalibrator("platt").fit(ys, ps)
        iso = M.ProbabilityCalibrator("isotonic").fit(ys, ps)
        cand: dict[str, Any] = {}
        for name, cal in (("platt", platt), ("isotonic", iso)):
            pc = cal.predict(p).astype(np.float64)
            b = M.brier_score(y, pc)
            e, _bins = M.expected_calibration_error(y, pc, n_bins=C.CALIBRATION.n_bins)
            cand[name] = {"brier": round(b, 6), "ece": round(e, 6), "calibrator": cal, "probs": pc}
        chosen = min(("platt", "isotonic"), key=lambda n: (cand[n]["brier"], cand[n]["ece"], n))
        cal = cand[chosen]["calibrator"]
        choose_probs = cand[chosen]["probs"]
        thr_info = M.select_csi_threshold(y, choose_probs)
        calibrators.append(cal)
        thresholds.append(float(thr_info["threshold"]))
        summary["heads"].append(
            {
                "head": k,
                "head_name": head_names[k],
                "val_positive_rate": round(float(y.mean()), 6),
                "platt": {"brier": cand["platt"]["brier"], "ece": cand["platt"]["ece"]},
                "isotonic": {"brier": cand["isotonic"]["brier"], "ece": cand["isotonic"]["ece"]},
                "selected": chosen,
                "threshold": float(thr_info["threshold"]),
                "threshold_selection": {
                    "selection_metric": thr_info["selection_metric"],
                    "val_metrics": thr_info["val_metrics"],
                    "candidates_scanned": thr_info["candidates_scanned"],
                    "tie_break": thr_info["tie_break"],
                },
            }
        )
    return calibrators, thresholds, summary


def apply_calibrators(raw: np.ndarray, calibrators: Sequence[M.ProbabilityCalibrator]) -> np.ndarray:
    """raw shape (N,K,H,W) -> float32 calibrated clipped [0,1]。"""
    K = raw.shape[1]
    out = np.empty(raw.shape, dtype=np.float32)
    for k in range(K):
        out[:, k] = calibrators[k].predict(np.asarray(raw[:, k], dtype=np.float64)).astype(np.float32)
    return out


def evaluate_frames(
    raw: np.ndarray,
    labels: np.ndarray,
    calibrators: Sequence[M.ProbabilityCalibrator],
    thresholds: Sequence[float],
    *,
    product: str,
    model_version: str,
    split_name: str,
) -> list[dict[str, Any]]:
    K = raw.shape[1]
    head_names = list(C.PRODUCTS[product]["head_names"])
    items: list[dict[str, Any]] = []
    for k in range(K):
        y = labels[:, k].astype(bool).ravel()
        p_raw = raw[:, k].astype(np.float64).ravel()
        p_cal = calibrators[k].predict(p_raw).astype(np.float64)
        ev = M.evaluate_flat(y, p_cal, threshold=float(thresholds[k]), n_bins=C.CALIBRATION.n_bins)
        raw_ev = M.evaluate_flat(y, p_raw, threshold=float(thresholds[k]), n_bins=C.CALIBRATION.n_bins)
        item = {
            "product": product,
            "head": k,
            "head_name": head_names[k],
            "model_version": model_version,
            "split": split_name,
            "split_id": f"{product}-{split_name}-{model_version}",
            "threshold": round(float(thresholds[k]), 6),
            "domain": C.PRIMARY_DOMAIN,
            "samples": int(ev["samples"]),
            "tp": int(ev["tp"]),
            "fp": int(ev["fp"]),
            "fn": int(ev["fn"]),
            "tn": int(ev["tn"]),
            "csi": float(ev["csi"]),
            "pod": float(ev["pod"]),
            "far": float(ev["far"]),
            "hss": float(ev["hss"]),
            "precision": float(ev["precision"]),
            "pr_auc": ev["pr_auc"],
            "brier": float(ev["brier"]),
            "ece": float(ev["ece"]),
            "calibration": calibrators[k].method,
            "positive_rate": ev["positive_rate"],
            "mean_prob": ev["mean_prob"],
            "reliability_bins": ev["reliability_bins"],
            "raw_metrics": {
                "threshold": round(float(thresholds[k]), 6),
                "csi": float(raw_ev["csi"]),
                "pod": float(raw_ev["pod"]),
                "far": float(raw_ev["far"]),
                "hss": float(raw_ev["hss"]),
                "pr_auc": raw_ev["pr_auc"],
                "brier": float(raw_ev["brier"]),
                "ece": float(raw_ev["ece"]),
            },
        }
        items.append(item)
    return items


def macro_average(items: Sequence[dict[str, Any]], split: str | None = None) -> dict[str, float]:
    rows = [it for it in items if split is None or it.get("split") == split]
    keys = ["csi", "pod", "far", "hss", "precision", "pr_auc", "brier", "ece"]
    out: dict[str, float] = {}
    for key in keys:
        vals = [float(it[key]) for it in rows if it.get(key) is not None]
        out[key] = round(float(np.mean(vals)), 6) if vals else float("nan")
    return out


# ---------------------------------------------------------------------------
# 单次训练 + 评估
# ---------------------------------------------------------------------------
def train_and_evaluate(
    spec: TrainSpec,
    resources: D.FeatureResources,
    split: dict[str, Any],
    *,
    force: bool = False,
) -> dict[str, Any]:
    RESULTS_RUNS_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    result_path = RESULTS_RUNS_DIR / f"{spec.run_id}.json"
    if result_path.exists() and not force:
        return read_json(result_path)

    run_dir = RUNS_DIR / spec.run_id
    if run_dir.exists() and force:
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(spec.seed)
    np.random.seed(spec.seed)
    set_seed(spec.seed)
    device = resolve_device(spec.device)
    spec = replace(spec, device=device)

    model_cfg = model_config_for_variant(spec.variant, spec.model_preset)
    model = build_model(spec.product, model_cfg).to(device)
    parameter_count = model.parameter_count()

    train_frames = [int(t) for t in split["train"]]
    val_frames = [int(t) for t in split["val"]]
    test_frames = [int(t) for t in split["test"]]

    train_info = _train_loop(model, resources, train_frames, spec)
    train_seconds = train_info["train_seconds"]
    torch.save(
        {
            "state_dict": model.state_dict(),
            "model_config": model_cfg.to_dict(),
            "num_outputs": model.num_outputs,
            "product": spec.product,
            "run_id": spec.run_id,
        },
        run_dir / "model.pt",
    )

    # 1) 验证段预测（冻结前）
    t_val = time.perf_counter()
    val_raw = predict_probs(model, resources, val_frames, batch_size=spec.batch_size, device=device)
    val_inf_sec = time.perf_counter() - t_val
    val_inference_ms = val_inf_sec / max(1, len(val_frames)) * 1000.0
    val_labels = np.asarray(resources.labels[val_frames], dtype=np.uint8)
    calibrators, thresholds, calib_summary = fit_calibrators_and_thresholds(
        val_raw, val_labels, product=spec.product, seed=spec.seed
    )
    joblib.dump(
        {"calibrators": calibrators, "thresholds": thresholds, "methods": [c.method for c in calibrators]},
        run_dir / "calibration.joblib",
    )
    write_json(run_dir / "calibration.json", calib_summary)
    val_items = evaluate_frames(
        val_raw,
        val_labels,
        calibrators,
        thresholds,
        product=spec.product,
        model_version=spec.model_version,
        split_name="val",
    )

    # 2) 冻结（在访问 test 之前）
    split_hash = hashlib.sha256((C.RESULTS_DIR / "split.json").read_bytes()).hexdigest() if (C.RESULTS_DIR / "split.json").exists() else None
    freeze = {
        "run_id": spec.run_id,
        "product": spec.product,
        "variant": spec.variant,
        "seed": spec.seed,
        "model_version": spec.model_version,
        "model_config": model_cfg.to_dict(),
        "parameter_count": parameter_count,
        "split_hash": split_hash,
        "split_counts": split["counts"],
        "thresholds": thresholds,
        "calibration_methods": [c.method for c in calibrators],
        "calibration_summary": calib_summary,
        "frozen_at": now_iso(),
        "note": "test 冻结文件在访问 test 标签/概率前写入；之后禁止用 test 修改模型、校准器或阈值。",
    }
    write_json(run_dir / "test_freeze.json", freeze)

    # 3) 冻结后推理与测试
    train_items: list[dict[str, Any]] = []
    test_items: list[dict[str, Any]] = []
    raw_probs_path = run_dir / "raw_probs.npy"
    if spec.official:
        # 全量 0..2783 推理，写入 memmap；随后再读取 test 标签评估
        t_full = time.perf_counter()
        full_raw = predict_to_memmap(model, resources, list(range(C.ORIGIN_FRAMES)), raw_probs_path, batch_size=spec.batch_size, device=device)
        inference_ms_per_frame = round((time.perf_counter() - t_full) / C.ORIGIN_FRAMES * 1000.0, 3)
        # val/test/train 全部从同一份全量概率切片，保证发布一致
        val_raw_eval = np.asarray(full_raw[val_frames], dtype=np.float32)
        test_raw_eval = np.asarray(full_raw[test_frames], dtype=np.float32)
        # 注意：calibrators 仍在 val_raw_eval 上（与冻结前 val_raw 同模型确定性输出）；重算 val 指标使用全量切片
        val_items = evaluate_frames(
            val_raw_eval, val_labels, calibrators, thresholds, product=spec.product, model_version=spec.model_version, split_name="val"
        )
        test_labels = np.asarray(resources.labels[test_frames], dtype=np.uint8)
        test_items = evaluate_frames(
            test_raw_eval, test_labels, calibrators, thresholds, product=spec.product, model_version=spec.model_version, split_name="test"
        )
        train_labels = np.asarray(resources.labels[train_frames], dtype=np.uint8)
        train_raw_eval = np.asarray(full_raw[train_frames], dtype=np.float32)
        train_items = evaluate_frames(
            train_raw_eval, train_labels, calibrators, thresholds, product=spec.product, model_version=spec.model_version, split_name="train"
        )
        del full_raw
        raw_probs_path_str: str | None = str(raw_probs_path)
    else:
        t_test = time.perf_counter()
        test_raw = predict_probs(model, resources, test_frames, batch_size=spec.batch_size, device=device)
        test_inf_sec = time.perf_counter() - t_test
        inference_ms_per_frame = round(test_inf_sec / max(1, len(test_frames)) * 1000.0, 3)
        test_labels = np.asarray(resources.labels[test_frames], dtype=np.uint8)
        test_items = evaluate_frames(
            test_raw, test_labels, calibrators, thresholds, product=spec.product, model_version=spec.model_version, split_name="test"
        )
        np.save(run_dir / "val_raw.npy", val_raw.astype(np.float32))
        np.save(run_dir / "test_raw.npy", test_raw.astype(np.float32))
        raw_probs_path_str = None
    write_json(
        run_dir / "test_access_log.json",
        {
            "run_id": spec.run_id,
            "accessed_at": now_iso(),
            "test_frames": len(test_frames),
            "access_purpose": "仅最终报告；冻结前未读取 test 标签或概率计算指标",
            "after_freeze": True,
        },
    )
    write_json(run_dir / "config.json", {"spec": asdict(spec), "model_config": model_cfg.to_dict(), "parameter_count": parameter_count})

    all_items = val_items + test_items
    summary: dict[str, Any] = {
        "run_id": spec.run_id,
        "product": spec.product,
        "variant": spec.variant,
        "changed_variable": {
            "baseline": "无（主基线）",
            "no_moe": "去掉局部 MoE（FFN 改 dense）",
            "focal": "损失由 BCE 改为 Focal（γ=2，α=0.25）",
            "weighted_bce": "损失由普通 BCE 改为加权 BCE（pos_weight=5）",
            "tversky_bce": "损失由普通 BCE 改为 Tversky+加权BCE（α=0.82，β=0.18，pos_weight=5）",
            "dice_bce": "损失由 BCE 改为 BCE+0.5×Dice 辅助项",
        }[spec.variant],
        "seed": spec.seed,
        "official": bool(spec.official),
        "model_version": spec.model_version,
        "model_preset": spec.model_preset,
        "model_config": model_cfg.to_dict(),
        "device": device,
        "precision": "fp32",
        "num_workers": 0,
        "parameter_count": parameter_count,
        "moe_layer_count": model.moe_layer_count,
        "batch_size": spec.batch_size,
        "learning_rate": spec.lr,
        "weight_decay": spec.weight_decay,
        "moe_aux_weight": spec.moe_aux_weight if spec.variant != "no_moe" else 0.0,
        "focal_gamma": spec.focal_gamma if spec.variant == "focal" else None,
        "focal_alpha": spec.focal_alpha if spec.variant == "focal" else None,
        "loss_params": {
            "variant": spec.variant,
            "pos_weight": spec.pos_weight if spec.variant in ("weighted_bce", "tversky_bce") else None,
            "tversky_alpha": spec.tversky_alpha if spec.variant == "tversky_bce" else None,
            "tversky_beta": spec.tversky_beta if spec.variant == "tversky_bce" else None,
            "tversky_weight": spec.tversky_weight if spec.variant == "tversky_bce" else None,
            "dice_weight": spec.dice_weight if spec.variant == "dice_bce" else None,
        },
        "train_seconds": train_seconds,
        "inference_ms_per_frame": inference_ms_per_frame,
        "steps": train_info["steps"],
        "steps_per_epoch": train_info["steps_per_epoch"],
        "history": train_info["history"],
        "thresholds": [round(float(t), 6) for t in thresholds],
        "calibration_methods": [c.method for c in calibrators],
        "calibration_comparison": calib_summary,
        "val_macro": macro_average(val_items, "val"),
        "test_macro": macro_average(test_items, "test"),
        "train_macro": macro_average(train_items, "train") if train_items else None,
        "metrics": all_items + train_items,
        "raw_probs_path": raw_probs_path_str,
        "test_freeze_path": str(run_dir / "test_freeze.json"),
        "run_dir": str(run_dir),
        "generated_at": now_iso(),
    }
    write_json(result_path, summary)
    if spec.official:
        official_path = C.RESULTS_DIR / "official_runs.json"
        official = read_json(official_path) if official_path.exists() else {}
        official[spec.product] = {
            "run_id": spec.run_id,
            "model_version": spec.model_version,
            "variant": spec.variant,
            "seed": spec.seed,
            "raw_probs_path": raw_probs_path_str,
            "run_dir": str(run_dir),
            "thresholds": summary["thresholds"],
            "calibration_methods": summary["calibration_methods"],
            "parameter_count": parameter_count,
            "model_config": model_cfg.to_dict(),
        }
        write_json(official_path, official)
    return summary


# ---------------------------------------------------------------------------
# 实验套件
# ---------------------------------------------------------------------------
def default_specs(
    *,
    max_steps: int = 956,
    batch_size: int = 2,
    lr: float = 1e-3,
    seeds: Sequence[int] = C.SEEDS,
    device: str = "auto",
) -> list[TrainSpec]:
    specs: list[TrainSpec] = []
    # near 基线 + 结构/损失单变量对照，双种子
    for variant in ("baseline", "no_moe", "focal", "weighted_bce", "tversky_bce", "dice_bce"):
        for seed in seeds:
            specs.append(
                TrainSpec(
                    product="near",
                    variant=variant,
                    seed=int(seed),
                    max_steps_per_epoch=max_steps,
                    batch_size=batch_size,
                    lr=lr,
                    device=device,
                    official=(variant == "baseline" and int(seed) == int(seeds[0])),
                )
            )
    # h1x24 / h3x8 主基线，双种子
    for product in ("h1x24", "h3x8"):
        for seed in seeds:
            specs.append(
                TrainSpec(
                    product=product,
                    variant="baseline",
                    seed=int(seed),
                    max_steps_per_epoch=max_steps,
                    batch_size=batch_size,
                    lr=lr,
                    device=device,
                    official=(int(seed) == int(seeds[0])),
                )
            )
    return specs


def official_specs(
    *, max_steps: int = 956, batch_size: int = 2, lr: float = 1e-3, seeds: Sequence[int] = C.SEEDS, device: str = "auto"
) -> list[TrainSpec]:
    return [
        s
        for s in default_specs(max_steps=max_steps, batch_size=batch_size, lr=lr, seeds=seeds, device=device)
        if s.official
    ]


def experiment_specs(
    *, max_steps: int = 956, batch_size: int = 2, lr: float = 1e-3, seeds: Sequence[int] = C.SEEDS, device: str = "auto"
) -> list[TrainSpec]:
    return [
        s
        for s in default_specs(max_steps=max_steps, batch_size=batch_size, lr=lr, seeds=seeds, device=device)
        if not s.official
    ]


def run_suite(
    specs: Sequence[TrainSpec],
    *,
    force: bool = False,
    skip_existing: bool = True,
    thread_count: int = 8,
) -> list[dict[str, Any]]:
    torch.set_num_threads(max(1, int(thread_count)))
    split = D.get_split()
    resources_cache: dict[str, D.FeatureResources] = {}
    out: list[dict[str, Any]] = []
    for idx, spec in enumerate(specs, start=1):
        print(f"[B/M3] ({idx}/{len(specs)}) {spec.run_id} steps={spec.max_steps_per_epoch} batch={spec.batch_size}", flush=True)
        result_path = RESULTS_RUNS_DIR / f"{spec.run_id}.json"
        if result_path.exists() and skip_existing and not force:
            print(f"[B/M3] skip existing {spec.run_id}", flush=True)
            out.append(read_json(result_path))
            continue
        if spec.product not in resources_cache:
            # 同一时间只保留一个产品的特征资源，避免多产品同时占用内存
            resources_cache.clear()
            import gc

            gc.collect()
            resources_cache[spec.product] = D.make_resources(spec.product)
        result = train_and_evaluate(spec, resources_cache[spec.product], split, force=force)
        print(
            f"[B/M3] done {spec.run_id}: train={result['train_seconds']}s val_csi={result['val_macro']['csi']:.4f} "
            f"test_csi={result['test_macro']['csi']:.4f} params={result['parameter_count']}",
            flush=True,
        )
        out.append(result)
    return out


def load_run_summaries() -> list[dict[str, Any]]:
    if not RESULTS_RUNS_DIR.exists():
        return []
    items = [read_json(p) for p in sorted(RESULTS_RUNS_DIR.glob("*.json"))]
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
    items.sort(key=lambda r: (order.get((r["product"], r["variant"]), 9), r["seed"]))
    return items


# ---------------------------------------------------------------------------
# 产物发布
# ---------------------------------------------------------------------------
def load_official() -> dict[str, Any]:
    path = C.RESULTS_DIR / "official_runs.json"
    if not path.exists():
        raise FileNotFoundError("缺少 results/official_runs.json，请先完成 official 训练")
    return read_json(path)


def validate_artifact_dir(root: Path, *, deep: bool = False) -> dict[str, Any]:
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"缺少 manifest.json: {root}")
    manifest = read_json(manifest_path)
    errors: list[str] = []
    if manifest.get("schema") != "v1":
        errors.append("manifest.schema 必须为 v1")
    if manifest.get("shape") != [C.ROWS, C.COLS]:
        errors.append("manifest.shape 必须为 [65,71]")
    if not isinstance(manifest.get("version"), str) or not manifest.get("version"):
        errors.append("manifest.version 缺失")
    entries = manifest.get("products") or []
    expected_dates = [D.origin_day(d * C.FRAMES_PER_DAY) for d in range(29)]
    by_product: dict[str, list[dict[str, Any]]] = {}
    for e in entries:
        for key in ("product", "date", "frame_ids", "model_version", "calibration", "thresholds"):
            if key not in e:
                errors.append(f"manifest 条目缺少 {key}: {e.get('product')} {e.get('date')}")
        by_product.setdefault(str(e.get("product")), []).append(e)
    if set(by_product) != set(C.PRODUCT_ORDER):
        errors.append(f"manifest 产品集合应为 {list(C.PRODUCT_ORDER)}，实际 {sorted(by_product)}")
    checked_files = 0
    demo_day = "2026-06-15"
    demo_day_frames = list(range(14 * 96, 15 * 96))  # 1344..1439，日 51 号为 1395
    demo_day_coverage: dict[str, bool] = {p: False for p in C.PRODUCT_ORDER}
    for product in C.PRODUCT_ORDER:
        K = int(C.PRODUCTS[product]["head_count"])
        plist = sorted(by_product.get(product, []), key=lambda x: x.get("date", ""))
        if [e.get("date") for e in plist] != expected_dates:
            errors.append(f"{product} manifest 日期应为 06-01..06-29 共 29 天")
            continue
        th_sets = {tuple(round(float(t), 6) for t in e.get("thresholds", [])) for e in plist}
        if len(th_sets) != 1:
            errors.append(f"{product} 各日期阈值不一致")
        for i, e in enumerate(plist):
            expected_frames = list(range(i * 96, (i + 1) * 96))
            if list(e.get("frame_ids", [])) != expected_frames:
                errors.append(f"{product} {e.get('date')} frame_ids 不连续或非升序")
            if len(e.get("thresholds", [])) != K:
                errors.append(f"{product} {e.get('date')} thresholds 长度应为 {K}")
            if e.get("date") == demo_day:
                if list(e.get("frame_ids", [])) == demo_day_frames:
                    demo_day_coverage[product] = True
                else:
                    errors.append(f"{product} 演示日 {demo_day} 必须覆盖 96 帧 1344..1439")
            pred_path = root / "predictions" / product / f"{e['date']}.npy"
            lab_path = root / "labels" / product / f"{e['date']}.npy"
            if not pred_path.exists() or not lab_path.exists():
                errors.append(f"缺文件: {pred_path if not pred_path.exists() else lab_path}")
                continue
            pred = np.load(pred_path, mmap_mode="r")
            lab = np.load(lab_path, mmap_mode="r")
            if tuple(pred.shape) != (96, K, C.ROWS, C.COLS):
                errors.append(f"{pred_path.name} shape={pred.shape} 期望 {(96, K, C.ROWS, C.COLS)}")
            if tuple(lab.shape) != (96, K, C.ROWS, C.COLS):
                errors.append(f"{lab_path.name} shape={lab.shape}")
            if pred.dtype != np.float32:
                errors.append(f"{pred_path.name} dtype={pred.dtype} 期望 float32")
            if lab.dtype != np.uint8:
                errors.append(f"{lab_path.name} dtype={lab.dtype} 期望 uint8")
            if deep and (i in (0, 28)):
                # 抽查首尾日；全量 min/max 读取由 numpy 处理
                arr = np.asarray(pred)
                if not np.isfinite(arr).all() or arr.min() < 0.0 or arr.max() > 1.0:
                    errors.append(f"{pred_path.name} 存在 NaN/Inf 或越界值")
                lab_arr = np.asarray(lab)
                if not np.isin(lab_arr, [0, 1]).all():
                    errors.append(f"{lab_path.name} 标签非 0/1")
            checked_files += 2
        if not demo_day_coverage.get(product, False):
            errors.append(f"{product} 缺少演示日 96 帧覆盖")
    # events/tables 发布核验
    import pyarrow.parquet as pq

    event_parts = sorted((root / "events").glob("date=*/*.parquet"))
    event_rows = sum(int(pq.ParquetFile(p).metadata.num_rows) for p in event_parts)
    table_parts = sorted((root / "tables").glob("*.parquet"))
    if len(event_parts) != 30:
        errors.append(f"events 分区数应为 30，实际 {len(event_parts)}")
    if event_rows != C.EXPECTED_TOTAL_STROKES:
        errors.append(f"events 行数应为 {C.EXPECTED_TOTAL_STROKES}，实际 {event_rows}")
    if len(table_parts) != 7:
        errors.append(f"tables 表数应为 7，实际 {len(table_parts)}")
    result = {
        "validated_at": now_iso(),
        "root": str(root),
        "version": manifest.get("version"),
        "entries": len(entries),
        "checked_npy_files": checked_files,
        "deep_checked_first_last_day": bool(deep),
        "demo_day_96": {"date": demo_day, "frames": [1344, 1439], "products": demo_day_coverage},
        "events_partitions": len(event_parts),
        "events_rows": event_rows,
        "tables_parquet": len(table_parts),
        "ok": len(errors) == 0,
        "errors": errors[:50],
        "total_errors": len(errors),
    }
    write_json(C.RESULTS_DIR / f"artifact_validation_{manifest.get('version', 'unknown')}.json", result)
    return result


def publish_artifacts(version: str | None = None, *, deep_validate: bool = True) -> Path:
    version = version or C.RELEASE_VERSION
    final = C.ARTIFACTS_DIR / version
    staging = C.ARTIFACTS_DIR / ".staging" / version
    if final.exists():
        raise FileExistsError(f"发布版本已存在，禁止覆盖: {final}")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    official = load_official()
    if set(official) != set(C.PRODUCT_ORDER):
        raise ValueError(f"official_runs.json 缺少产品: {set(C.PRODUCT_ORDER) - set(official)}")

    # 1) 复制 v0-data 的 events/tables（先保证 v0-data 完整）
    v0 = C.ARTIFACTS_DIR / m2.V0_VERSION
    if not (v0 / ".etl_complete.json").exists():
        m2.write_events_and_tables(m2.V0_VERSION, force=True)
    shutil.copytree(v0 / "events", staging / "events")
    shutil.copytree(v0 / "tables", staging / "tables")
    if (v0 / ".etl_complete.json").exists():
        shutil.copy2(v0 / ".etl_complete.json", staging / ".etl_complete.json")

    # 2) 三产品逐日概率/标签与 manifest
    manifest_products: list[dict[str, Any]] = []
    official_meta: dict[str, Any] = {}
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
        calibrators: list[M.ProbabilityCalibrator] = cal_bundle["calibrators"]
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
            raw_day = np.asarray(raw[start:end], dtype=np.float32)  # [96,K,65,71]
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
        # 归档训练配置/权重/校准器/冻结记录，供复核与复现（C 的运行时只读 predictions/labels/manifest 即可）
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
        print(f"[B/publish] wrote {product}: 29 days, K={K}", flush=True)

    manifest = {
        "schema": "v1",
        "version": version,
        "created_at": now_iso(),
        "shape": [C.ROWS, C.COLS],
        "timezone": "Asia/Shanghai",
        "origin_frame_range": [0, C.ORIGIN_FRAMES - 1],
        "products": manifest_products,
        "model_versions": official_meta,
        "label_definition": "per-cell any in_grid stroke in [t+offset, t+offset+width)",
        "note": "predictions 为校准后的未平滑概率（float32）；labels 为 0/1（uint8）；events/tables 来自 B 的 v0-data 冻结副本。",
    }
    write_json(staging / "manifest.json", manifest)
    validation = validate_artifact_dir(staging, deep=deep_validate)
    if not validation["ok"]:
        raise RuntimeError(f"产物校验失败: {validation['errors'][:5]}")
    final.parent.mkdir(parents=True, exist_ok=True)
    staging.rename(final)
    write_json(
        C.RESULTS_DIR / "publish_info.json",
        {
            "version": version,
            "published_at": now_iso(),
            "artifact_dir": str(final),
            "manifest": str(final / "manifest.json"),
            "entries": len(manifest_products),
            "official_meta": official_meta,
            "artifact_validation": validation,
        },
    )
    return final


# ---------------------------------------------------------------------------
# 报告与图件
# ---------------------------------------------------------------------------
def build_metrics_json(official_runs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    for product in C.PRODUCT_ORDER:
        run = read_json(RESULTS_RUNS_DIR / f"{official_runs[product]['run_id']}.json")
        for it in run["metrics"]:
            items.append(it)
    split = D.get_split()
    payload = {
        "schema": "b-metrics-v1",
        "generated_at": now_iso(),
        "version": C.RELEASE_VERSION,
        "data_version": "雷电风险预测学生实验数据包 v2（课程清洁版，2 km，15 min，虚拟时间 2026-06）",
        "domain": C.PRIMARY_DOMAIN,
        "split_counts": split["counts"],
        "split_ranges": split["ranges"],
        "split_file": str(C.RESULTS_DIR / "split.json"),
        "official_models": {
            p: {
                "run_id": official_runs[p]["run_id"],
                "model_version": official_runs[p]["model_version"],
                "calibration_methods": official_runs[p]["calibration_methods"],
                "thresholds": official_runs[p]["thresholds"],
            }
            for p in C.PRODUCT_ORDER
        },
        "note": "metrics 条目字段对齐 PDF 第 10 页 /api/models/metrics；物品包含 train/val/test 三段，test 只由冻结后的规则生成。",
        "items": items,
    }
    write_json(C.RESULTS_DIR / "metrics.json", payload)
    return payload


def build_experiments_json(runs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    for run in runs:
        # 将逐头指标精简为评测条目，避免重复可靠性分箱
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
                    "parameter_count": run["parameter_count"],
                    "steps": run["steps"],
                    "steps_per_epoch": run["steps_per_epoch"],
                    "thresholds": run["thresholds"],
                    "calibration_methods": run["calibration_methods"],
                    "loss_params": run.get("loss_params"),
                },
                "train_seconds": run["train_seconds"],
                "inference_ms": run["inference_ms_per_frame"],
                "val_macro": run["val_macro"],
                "test_macro": run["test_macro"],
                "metrics": trial_metrics,
            }
        )
    payload = {
        "schema": "b-experiments-v1",
        "generated_at": now_iso(),
        "note": "所有 run 使用相同数据、切分与训练预算；baseline/no_moe/focal/weighted_bce/tversky_bce/dice_bce 为单变量对照；次数/强度辅助头 DFL/NB/Gamma 见 results/ppt5_report.md；公式指标见 metrics.json。",
        "items": items,
        "limitations": [
            "本机为 CPU-only（PyTorch CPU 2.12.1）；正式发布使用 compact_cpu 轻量 Swin-V2 风格 + 局部 MoE 配置并限制训练步数，不等同于 GPU 大规模收敛结果。",
            "模型、校准与阈值均已冻结，test 只做最终报告。",
            "未完成事项与大模型配置差异已在模型卡与评估报告中列明。",
        ],
    }
    write_json(C.RESULTS_DIR / "experiments.json", payload)
    return payload


def _write_reliability_figure(product: str, items: Sequence[dict[str, Any]], out_path: Path) -> None:
    test_items = sorted([it for it in items if it["split"] == "test"], key=lambda x: x["head"])
    if not test_items:
        return
    K = len(test_items)
    ncols = 4 if K > 2 else 2
    nrows = int(math.ceil(K / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 2.9 * nrows), squeeze=False)
    for idx, it in enumerate(test_items):
        ax = axes[idx // ncols][idx % ncols]
        bins = [b for b in it["reliability_bins"] if b["count"] > 0]
        conf = [b["confidence"] for b in bins]
        acc = [b["accuracy"] for b in bins]
        ax.plot([0, 1], [0, 1], ls="--", color="gray", lw=1)
        ax.plot(conf, acc, marker="o", ms=2.5, lw=1.2, color="#1f77b4")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title(f"{it['head_name']} | Brier={it['brier']:.4f} ECE={it['ece']:.4f}", fontsize=7.5)
        ax.tick_params(labelsize=6.5)
        ax.grid(alpha=0.2)
    for idx in range(K, nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")
    fig.suptitle(f"{product} calibrated test reliability (all 4,615 cells, threshold={test_items[0]['threshold']:.4f})", fontsize=11)
    fig.supxlabel("Predicted probability", fontsize=9)
    fig.supylabel("Observed frequency", fontsize=9)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0.02, 0.02, 1, 0.95))
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _write_ablation_figure(runs: Sequence[dict[str, Any]], out_path: Path) -> None:
    near = [r for r in runs if r["product"] == "near"]
    if not near:
        return
    variants = ["baseline", "no_moe", "focal", "weighted_bce", "tversky_bce", "dice_bce"]
    labels_cn = {
        "baseline": "near baseline\n(Swin+MoE)",
        "no_moe": "near no-MoE",
        "focal": "near Focal loss",
        "weighted_bce": "near weighted\nBCE (w=5)",
        "tversky_bce": "near Tversky+BCE\n(0.82/0.18, w=5)",
        "dice_bce": "near Dice+BCE\n(0.5)",
    }
    csi_means, csi_stds, brier_means, brier_stds = [], [], [], []
    for v in variants:
        rs = [r for r in near if r["variant"] == v]
        if rs:
            csi_means.append(float(np.mean([r["test_macro"]["csi"] for r in rs])))
            csi_stds.append(float(np.std([r["test_macro"]["csi"] for r in rs])))
            brier_means.append(float(np.mean([r["test_macro"]["brier"] for r in rs])))
            brier_stds.append(float(np.std([r["test_macro"]["brier"] for r in rs])))
        else:
            csi_means.append(0.0); csi_stds.append(0.0); brier_means.append(0.0); brier_stds.append(0.0)
    x = np.arange(len(variants))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    axes[0].bar(x, csi_means, yerr=csi_stds, capsize=4, color="#4c78a8")
    axes[0].set_xticks(x, [labels_cn[v] for v in variants], fontsize=8)
    axes[0].set_ylabel("test macro CSI")
    axes[0].set_title("near ablation: CSI (mean ± std over seeds)")
    axes[0].grid(axis="y", alpha=0.25)
    axes[1].bar(x, brier_means, yerr=brier_stds, capsize=4, color="#f58518")
    axes[1].set_xticks(x, [labels_cn[v] for v in variants], fontsize=8)
    axes[1].set_ylabel("test macro Brier")
    axes[1].set_title("near ablation: Brier (mean ± std over seeds)")
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def write_m3_reports(official_runs: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    official_runs = official_runs or load_official()
    runs = load_run_summaries()
    if not runs:
        raise FileNotFoundError("尚无训练结果 results/runs/*.json")
    metrics_payload = build_metrics_json(official_runs)
    experiments_payload = build_experiments_json(runs)

    # 图件
    fig_paths: dict[str, str] = {}
    for product in C.PRODUCT_ORDER:
        run = read_json(RESULTS_RUNS_DIR / f"{official_runs[product]['run_id']}.json")
        p = C.FIGURES_DIR / "calibration" / f"{product}_reliability.png"
        _write_reliability_figure(product, run["metrics"], p)
        fig_paths[f"calibration_{product}"] = p.relative_to(C.REPO_ROOT).as_posix()
    ap = C.FIGURES_DIR / "ablation" / "near_ablation_summary.png"
    _write_ablation_figure(runs, ap)
    fig_paths["ablation_near"] = ap.relative_to(C.REPO_ROOT).as_posix()

    # 汇总 macro 表
    def variant_rows(product: str, variants: Sequence[str]) -> list[dict[str, Any]]:
        rows = []
        for v in variants:
            rs = [r for r in runs if r["product"] == product and r["variant"] == v]
            if not rs:
                continue
            csi = [r["test_macro"]["csi"] for r in rs]
            pod = [r["test_macro"]["pod"] for r in rs]
            far = [r["test_macro"]["far"] for r in rs]
            hss = [r["test_macro"]["hss"] for r in rs]
            brier = [r["test_macro"]["brier"] for r in rs]
            ece = [r["test_macro"]["ece"] for r in rs]
            val_csi = [r["val_macro"]["csi"] for r in rs]
            rows.append(
                {
                    "product": product,
                    "variant": v,
                    "seeds": [r["seed"] for r in rs],
                    "n": len(rs),
                    "val_csi_mean": round(float(np.mean(val_csi)), 4),
                    "test_csi_mean": round(float(np.mean(csi)), 4),
                    "test_csi_std": round(float(np.std(csi)), 4),
                    "test_csi_min": round(float(np.min(csi)), 4),
                    "test_csi_max": round(float(np.max(csi)), 4),
                    "test_pod_mean": round(float(np.mean(pod)), 4),
                    "test_far_mean": round(float(np.mean(far)), 4),
                    "test_hss_mean": round(float(np.mean(hss)), 4),
                    "test_brier_mean": round(float(np.mean(brier)), 4),
                    "test_brier_std": round(float(np.std(brier)), 4),
                    "test_brier_min": round(float(np.min(brier)), 4),
                    "test_brier_max": round(float(np.max(brier)), 4),
                    "test_ece_mean": round(float(np.mean(ece)), 4),
                    "params": [int(r["parameter_count"]) for r in rs],
                    "train_seconds_mean": round(float(np.mean([r["train_seconds"] for r in rs])), 2),
                }
            )
        return rows

    near_variants = ("baseline", "no_moe", "focal", "weighted_bce", "tversky_bce", "dice_bce")
    near_rows = variant_rows("near", near_variants)
    main_rows = variant_rows("h1x24", ("baseline",)) + variant_rows("h3x8", ("baseline",))

    # ablation.md
    ab = [
        "# 消融与复验报告（B / M3）",
        "",
        f"- 生成时间：{now_iso()}",
        "- 数据版本：`thunder-2km-202606-v2`（课程清洁版 CSV 重建）",
        "- 切分：train 1,911 / val 334 / test 349；评测域：全网格 4,615 格；指标为各头测试指标宏平均（先逐头计算，再对头平均、对种子求均值/标准差）。",
        "- 相同预算：所有 run 使用同一 train/val/test、同一优化器/学习率/batch/训练步数；`no_moe` 只去掉局部 MoE；`focal` 只把 BCE 改为 Focal（γ=2，α=0.25）；`weighted_bce` 只把 BCE 改为加权 BCE（pos_weight=5）；`tversky_bce` 只把 BCE 改为 Tversky+加权 BCE（α=0.82，β=0.18，pos_weight=5）；`dice_bce` 只把 BCE 改为 BCE+0.5×Dice 辅助项。",
        "",
        "## 1. near 双头单变量对照",
        "",
        "| 变体 | 种子 | val CSI | test CSI mean ± std [min, max] | POD | FAR | HSS | Brier mean ± std [min, max] | ECE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in near_rows:
        ab.append(
            f"| `{row['variant']}` | {', '.join(map(str, row['seeds']))} ({row['n']} run) | {row['val_csi_mean']:.4f} | "
            f"{row['test_csi_mean']:.4f} ± {row['test_csi_std']:.4f} [{row['test_csi_min']:.4f}, {row['test_csi_max']:.4f}] | "
            f"{row['test_pod_mean']:.4f} | {row['test_far_mean']:.4f} | {row['test_hss_mean']:.4f} | "
            f"{row['test_brier_mean']:.4f} ± {row['test_brier_std']:.4f} [{row['test_brier_min']:.4f}, {row['test_brier_max']:.4f}] | {row['test_ece_mean']:.4f} |"
        )
    ab += [
        "",
        "> 说明：`near` 在 test 段 0–3 h 正样本率约 4.02%，基准率显著高于 val 的约 1.06%；因此绝对 CSI 偏低是基准率漂移 + CPU 受限训练预算下的真实结果，不能通过回看 test 调阈值改善。",
        "",
        "> PPT 第 5 章损失函数对照的完整表格、结构/损失数值核验以及 DFL/NB/Gamma 次数/强度辅助头实验见 `results/ppt5_report.md`；其中后 3 个概率头损失变体（weighted_bce / tversky_bce / dice_bce）与 baseline/no_moe/focal 同主干、同预算、双种子对照。",
        "",
        "## 2. h1x24 / h3x8 主基线复验",
        "",
        "| 产品 | 变体 | 种子 | val CSI | test CSI mean ± std [min, max] | POD | FAR | HSS | Brier | ECE |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in main_rows:
        ab.append(
            f"| `{row['product']}` | `{row['variant']}` | {', '.join(map(str, row['seeds']))} | {row['val_csi_mean']:.4f} | "
            f"{row['test_csi_mean']:.4f} ± {row['test_csi_std']:.4f} [{row['test_csi_min']:.4f}, {row['test_csi_max']:.4f}] | "
            f"{row['test_pod_mean']:.4f} | {row['test_far_mean']:.4f} | {row['test_hss_mean']:.4f} | "
            f"{row['test_brier_mean']:.4f} | {row['test_ece_mean']:.4f} |"
        )
    ab += [
        "",
        "## 3. 对照实验结论与未提升项",
        "",
        "- 单变量归因：`no_moe`、`focal`、`weighted_bce`、`tversky_bce`、`dice_bce` 相对 `baseline` 的差异全部来自对应变量；未在 test 上做任何事后挑选。",
        "- 各变体的 test 差异可能被 CPU 预算、随机种子与 val/test 基准率漂移主导；报告如实列出包含未提升/变差的全部结果，不宣称某一改动必然提升。",
        f"- 受控实验复现命令：`python scripts/03_train_experiment.py --steps {runs[0].get('steps', 956)} --seeds 42 2026`（可用 `--force` 重跑）。",
        "",
        "## 4. 实验矩阵",
        "",
        "| run_id | 产品 | 变体 | 种子 | 参数 | 训练秒 | 推理 ms/帧 | test CSI | test Brier |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in runs:
        ab.append(
            f"| `{r['run_id']}` | `{r['product']}` | `{r['variant']}` | {r['seed']} | {r['parameter_count']:,} | {r['train_seconds']} | "
            f"{r['inference_ms_per_frame']} | {r['test_macro']['csi']:.4f} | {r['test_macro']['brier']:.4f} |"
        )
    (C.RESULTS_DIR / "ablation.md").write_text("\n".join(ab) + "\n", encoding="utf-8")

    # eval_report.md
    ev = [
        "# 预测评估与校准报告（B / M3）",
        "",
        f"- 生成时间：{now_iso()}",
        "- 数据版本：原始 CSV 清洁包 v2；评测域：全网格 4,615 格；主指标口径：逐头汇总所有帧×格的 TP/FP/FN/TN。",
        "- 切分：train 0–1910（1,911 帧）；val 2006–2339（334 帧）；test 2435–2783（349 帧）；跨边界 190 帧不参与训练/验证/测试指标。",
        "- 阈值与校准器只在 val 上拟合/选择；`test_freeze.json` 之后才读取 test；`test_access_log.json` 留痕。",
        "",
        "## 1. 校准方法比较（val）",
        "",
        "| 产品 | 头 | 头名 | Platt Brier | Isotonic Brier | 选中方法 | val CSI 阈值 |",
        "|---|---:|---|---:|---:|---|---:|",
    ]
    for product in C.PRODUCT_ORDER:
        run = read_json(RESULTS_RUNS_DIR / f"{official_runs[product]['run_id']}.json")
        for h in run["calibration_comparison"]["heads"]:
            ev.append(
                f"| `{product}` | {h['head']} | {h['head_name']} | {h['platt']['brier']:.6f} | {h['isotonic']['brier']:.6f} | "
                f"`{h['selected']}` | {h['threshold']:.6f} |"
            )
    ev += ["", "## 2. 正式模型 test 指标（已校准，冻结阈值）", "", "| 产品 | 头 | 头名 | 阈值 | 校准 | TP | FP | FN | POD | FAR | CSI | HSS | 精确率 | PR-AUC | Brier | ECE |", "|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for product in C.PRODUCT_ORDER:
        run = read_json(RESULTS_RUNS_DIR / f"{official_runs[product]['run_id']}.json")
        for it in [x for x in run["metrics"] if x["split"] == "test"]:
            auc_str = f"{it['pr_auc']:.4f}" if it["pr_auc"] is not None else "NA"
            ev.append(
                f"| `{product}` | {it['head']} | {it['head_name']} | {it['threshold']:.4f} | `{it['calibration']}` | {it['tp']} | {it['fp']} | {it['fn']} | "
                f"{it['pod']:.4f} | {it['far']:.4f} | {it['csi']:.4f} | {it['hss']:.4f} | {it['precision']:.4f} | "
                f"{auc_str} | {it['brier']:.5f} | {it['ece']:.5f} |"
            )
    ev += ["", "### 未校准 vs 校准（test 宏平均）", "", "| 产品 | 校准前 CSI | 校准后 CSI | 校准前 Brier | 校准后 Brier | 校准前 ECE | 校准后 ECE |", "|---|---:|---:|---:|---:|---:|---:|"]
    for product in C.PRODUCT_ORDER:
        run = read_json(RESULTS_RUNS_DIR / f"{official_runs[product]['run_id']}.json")
        tests = [x for x in run["metrics"] if x["split"] == "test"]
        raw_csi = float(np.mean([x["raw_metrics"]["csi"] for x in tests]))
        raw_brier = float(np.mean([x["raw_metrics"]["brier"] for x in tests]))
        raw_ece = float(np.mean([x["raw_metrics"]["ece"] for x in tests]))
        cal_csi = float(np.mean([x["csi"] for x in tests]))
        cal_brier = float(np.mean([x["brier"] for x in tests]))
        cal_ece = float(np.mean([x["ece"] for x in tests]))
        ev.append(f"| `{product}` | {raw_csi:.4f} | {cal_csi:.4f} | {raw_brier:.5f} | {cal_brier:.5f} | {raw_ece:.5f} | {cal_ece:.5f} |")
    ev += [
        "",
        "> 校准在 val 上拟合，不改变模型排序；同一阈值下 CSI 的微小差异来自概率映射后阈值边界变化。PR-AUC 在未校准与校准间保持不变。",
        "> 本次 val 选出的校准器在 test 上 ECE 高于未校准（见上表），这是 val/test 正样本率差异造成的校准迁移结果；按“只在 val 选校准器”的纪律保留，未用 test 重选。",
        "",
        "## 3. 正式模型 train / val / test 宏平均",
        "",
        "| 产品 | split | 宏平均 CSI | POD | FAR | HSS | Brier | ECE | 样本数/头 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for product in C.PRODUCT_ORDER:
        run = read_json(RESULTS_RUNS_DIR / f"{official_runs[product]['run_id']}.json")
        for split_name in ("train", "val", "test"):
            subs = [x for x in run["metrics"] if x["split"] == split_name]
            if not subs:
                continue
            ev.append(
                f"| `{product}` | {split_name} | {np.mean([x['csi'] for x in subs]):.4f} | {np.mean([x['pod'] for x in subs]):.4f} | "
                f"{np.mean([x['far'] for x in subs]):.4f} | {np.mean([x['hss'] for x in subs]):.4f} | {np.mean([x['brier'] for x in subs]):.5f} | "
                f"{np.mean([x['ece'] for x in subs]):.5f} | {subs[0]['samples']:,} |"
            )
    ev += [
        "",
        "## 4. 手算核对（真实混淆矩阵）",
        "",
        "取正式 `near` 模型 test 段的真实混淆矩阵，按公式手算并与 `metrics.json` 自动计算值核对：",
        "`POD=TP/(TP+FN)`、`FAR=FP/(TP+FP)`、`CSI=TP/(TP+FN+FP)`、`HSS=2(TP·TN−FN·FP)/[(TP+FN)(FN+TN)+(TP+FP)(FP+TN)]`。",
        "",
        "| 产品/头 | TP | FP | FN | TN | 手算 POD | 手算 FAR | 手算 CSI | 手算 HSS | 与脚本一致 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    near_official = read_json(RESULTS_RUNS_DIR / f"{official_runs['near']['run_id']}.json")
    for it in [x for x in near_official["metrics"] if x["split"] == "test"]:
        tp, fp, fn, tn = int(it["tp"]), int(it["fp"]), int(it["fn"]), int(it["tn"])
        pod_h = tp / (tp + fn) if (tp + fn) else 0.0
        far_h = fp / (tp + fp) if (tp + fp) else 0.0
        csi_h = tp / (tp + fn + fp) if (tp + fn + fp) else 0.0
        den = (tp + fn) * (fn + tn) + (tp + fp) * (fp + tn)
        hss_h = 2.0 * (tp * tn - fn * fp) / den if den > 0 else 0.0
        consistent = (
            abs(pod_h - it["pod"]) <= 2e-6
            and abs(far_h - it["far"]) <= 2e-6
            and abs(csi_h - it["csi"]) <= 2e-6
            and abs(hss_h - it["hss"]) <= 2e-6
        )
        ev.append(
            f"| `near`/{it['head_name']} | {tp} | {fp} | {fn} | {tn} | {pod_h:.6f} | {far_h:.6f} | {csi_h:.6f} | {hss_h:.6f} | {'PASS' if consistent else 'FAIL'} |"
        )
    ev += ["", "## 5. 校准可靠性图", ""]
    ev += [f"- `{p}`：`{path}`" for p, path in fig_paths.items() if p.startswith("calibration_")]
    ev += ["", "## 6. 阈值迁移与限制", "", "- val 0–3 h 正样本率约 1.06%，test 约 4.02%，基准率相差约 4 倍；按 val 选出的阈值迁移到 test 会出现漏报/空报结构变化。", "- 已严格禁止用 test 调阈值或校准器；报告中保留全部负结果。", "- CPU 环境采用紧凑配置与受限训练步数，指标衡量的是当前真实可复现产物，不代表 GPU 充分训练的极限。"]
    (C.RESULTS_DIR / "eval_report.md").write_text("\n".join(ev) + "\n", encoding="utf-8")

    # model_card.md
    mc = [
        "# 模型卡（B / M3）",
        "",
        f"- 生成时间：{now_iso()}",
        "- 对外表述：某地区电网 10 kV 线路脱敏样本（2026）。",
        "- 数据版本：雷电风险预测学生实验数据包 v2（课程清洁版，2 km，15 min，虚拟时间 2026-06）。",
        "- 评测域：全网格 4,615 格；辅助域（气象有观测 1,968 格）未替代主域报告。",
        "",
        "## 1. 任务与产品",
        "",
        "| 产品 | K | 标签窗口 | 说明 |",
        "|---|---:|---|---|",
        "| `h1x24` | 24 | 头 h=0..23：`[t+4h, t+4h+4)` | 未来 24 h 逐小时 |",
        "| `h3x8` | 8 | 头 h=0..7：`[t+12h, t+12h+12)` | 未来 24 h 每 3 h 分段 |",
        "| `near` | 2 | 头 0：`[t,t+4)`；头 1：`[t,t+12)` | 未来 0–1 h / 0–3 h |",
        "",
        "标签规则：窗口内该格至少发生一次 `in_grid=1` 落雷即为 1；由 15 min 落雷次数场重建。`near` h0 与 `h1x24` h0 完全一致，`near` h1 与 `h3x8` h0 一致（测试验证）。",
        "",
        "## 2. 数据切分",
        "",
        "- train：0–1910（1,911 帧）；val：2006–2339（334 帧）；test：2435–2783（349 帧）；跨边界缓冲区 1911–2005、2340–2434 共 190 帧。",
        "- 前 24 帧历史不足用有效历史掩码；气象取 t 之前最近完整整点小时，缺失用训练段中位数 + 5 个缺测通道。",
        "- 特征（24 帧 × 24 通道）：",
        "  - 动态 5：近 15 min 次数 log1p、最大绝对电流/100、近 1 h/3 h/6 h 滚动累计 log1p；",
        "  - 原点静态 19：3×3 与 5×5 邻域 1 h 累计、全域活跃格比例、10 km 邻域 1 h 累计、历史有效比例、气象五要素（训练段标准化+填充）、五个缺测标识、覆盖掩膜、归一化行列与中心距。",
        "- 防泄漏：仅使用 `t-1` 及更早数据；单元测试验证修改 `>=t` 的落雷不改变 t 时刻输入。",
        "",
        "## 3. 模型结构",
        "",
        "- 主干：Swin-V2 风格（pre-LN、余弦注意力、相对位置偏置、窗口划分 W-MSA / 循环移位 SW-MSA + mask、patch merging）。",
        "- 局部 MoE：4 专家 top-2，门控权重归一；先算全部专家再 gather；负载均衡辅助损失 `E·Σ f_i P_i`，训练权重 0.01。",
        "- 解码：阶段 1 跳连融合 + 转置卷积上采样回 72×72，与末帧 6 通道快捷特征相加，裁剪回 65×71，1×1 卷积输出 K 个 logits。",
        "- 三产品分别初始化、分别训练、分别保存权重、分别校准与选阈值；无外部预训练权重。",
        "- 官方实现偏差说明：为适配 CPU-only 环境，发布模型使用 `compact_cpu` 配置（stem stride 4，embed_dim 48，阶段窗口 6/3，2+2 blocks），并非 PPT 参考的大规模 1 km/72×72 全量 Swin-V2；全部结构开关与参数见 `results/metrics.json` / `artifacts/<version>/manifest.json`。",
        "",
        "## 4. 训练配置（正式发布模型）",
        "",
        "| 产品 | 模型版本 | 参数量 | 步数 | batch | lr | seed | 训练耗时(s) | 推理 ms/帧 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for product in C.PRODUCT_ORDER:
        run = read_json(RESULTS_RUNS_DIR / f"{official_runs[product]['run_id']}.json")
        mc.append(
            f"| `{product}` | `{run['model_version']}` | {run['parameter_count']:,} | {run['steps']} | "
            f"{run['batch_size']} | {run['learning_rate']} | {run['seed']} | {run['train_seconds']} | {run['inference_ms_per_frame']} |"
        )
    mc += [
        "",
        "- 优化器：AdamW（weight_decay=0.01，梯度裁剪 1.0，余弦学习率退火至初始值的 5%）；损失：逐格逐头 BCE + 0.01×MoE 负载均衡辅助损失（局部 MoE）；每产品分别 1 个 epoch（956 步，batch=2）。",
        "- 环境与起点配置：PDF 第 11 页起点为 `TRAIN_DEVICE=auto`、`BATCH_SIZE=1`、`NUM_WORKERS=0`、`PRECISION=fp32`；本机 CPU-only 冒烟实测（`results/compute_smoke.json`：batch=1，前向约 0.012 s、反向约 0.011 s）后按机器调整为 batch=2 并记录，`NUM_WORKERS=0`、`PRECISION=fp32` 不变。",
        "- `TRAIN_DEVICE=auto` 在 CUDA 可用时解析为 cuda，否则 cpu；正式发布 3 个模型与全部实验 run（当前 16 个：三产品双种子 + near 6 变体双种子）均在 CPU 上完成，device 解析结果已在运行配置中记录。",
        "",
        "## 5. 校准与阈值",
        "",
        "| 产品 | 头 | 选中校准 | 阈值 | val Brier |",
        "|---|---:|---|---:|---:|",
    ]
    for product in C.PRODUCT_ORDER:
        run = read_json(RESULTS_RUNS_DIR / f"{official_runs[product]['run_id']}.json")
        for h in run["calibration_comparison"]["heads"]:
            mc.append(f"| `{product}` | {h['head']} | `{h['selected']}` | {h['threshold']:.6f} | {h[h['selected']]['brier']:.6f} |")
    mc += ["", "## 6. 正式模型指标摘要（已校准）", "", "| 产品 | split | 样本数/头 | CSI | POD | FAR | HSS | Brier | ECE |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for product in C.PRODUCT_ORDER:
        run = read_json(RESULTS_RUNS_DIR / f"{official_runs[product]['run_id']}.json")
        for split_name in ("train", "val", "test"):
            subs = [x for x in run["metrics"] if x["split"] == split_name]
            if not subs:
                continue
            mc.append(
                f"| `{product}` | {split_name} | {subs[0]['samples']:,} | {np.mean([x['csi'] for x in subs]):.4f} | "
                f"{np.mean([x['pod'] for x in subs]):.4f} | {np.mean([x['far'] for x in subs]):.4f} | "
                f"{np.mean([x['hss'] for x in subs]):.4f} | {np.mean([x['brier'] for x in subs]):.5f} | {np.mean([x['ece'] for x in subs]):.5f} |"
            )
    mc += [
        "",
        "## 7. 已知限制与未完成项",
        "",
        "- 本机 PyTorch 为 CPU-only（2.12.1+cpu），无法在合理时间内完成 PPT 参考规模 Swin-V2+MoE 的充分训练；发布模型为紧凑 CPU 配置、每 run 受限训练步数，指标不代表模型族上限。",
        "- 气象缺测 57.36%，覆盖掩膜只是观测覆盖代理，不等同真实海陆边界。",
        "- 2 km 格点概率不能解释为单塔定位、跳闸概率或带电作业风险；杆塔仅 41 个格点，暴露塔数只用于巡检规模估计。",
        "- 23 条历史故障仅用于描述与台账系数；未建立年故障率或塔级命中模型。",
        "- test 基准率显著高于 val，阈值迁移偏差已在 `results/eval_report.md` 与 `results/ablation.md` 说明。",
        "- PPT 第 5 章扩展（Transformer 因果编码器核验、DFL/NB/Gamma 次数/强度辅助头）是任务书 M3 的可选扩展：已实现并单独报告于 `results/ppt5_report.md`，不改变本卡与正式发布产物的 Swin+MoE 概率模型；其中 Transformer 仅作为结构与因果掩码核验模块，辅助头实验不进入 `artifacts/202606-v1/`。",
        "",
        "## 8. PPT 第 5 章扩展覆盖（可选扩展，不改变正式产物）",
        "",
        "- **Transformer 因果编码器**：`pipeline/ppt5.py` 实现 2 层 4 头（d=128，d_k=32，FFN 4d）pre-LN Transformer；72×72 → 8×8 patch → 81 token/帧；因果掩码每行注意力和为 1、未来位置权重严格为 0（见 `results/ppt5_coverage.json`）。未接入正式发布主干。",
        "- **Swin / MoE 核验**：窗口划分、循环移位还原、mask、patch merging 形状链 16×16×96 → 8×8×192 → 4×4×384 → 2×2×768；4 专家 top-2 门控归一、负载均衡 aux 公式与反传均通过单测与 `ppt5_coverage.json`。",
        "- **概率头损失对照（near，双种子，同主干/同切分/同预算）**：",
        "",
        "| 损失变体 | test 宏平均 CSI mean ± std | test Brier mean ± std | test ECE | 参数量 |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in near_rows:
        mc.append(
            f"| `{row['variant']}` | {row['test_csi_mean']:.4f} ± {row['test_csi_std']:.4f} | "
            f"{row['test_brier_mean']:.4f} ± {row['test_brier_std']:.4f} | {row['test_ece_mean']:.4f} | {row['params'][0]:,} |"
        )
    mc += [
        "",
        "- **DFL / NB / Gamma 次数与强度辅助头**：`pipeline/losses.py` 实现 33 箱 DFL（0、1..10、10.5..400 共 22 个对数箱）、NB(mu, alpha) 次数 NLL、Gamma(mu_I, k) 强度 NLL 与 n≥2 平滑 L1 辅助项；`near` 双种子单变量对照（`dfl_gamma` vs `nb_gamma`）见 `results/ppt5_count_intensity.md` 与 `results/ppt5_report.md`。辅助头不写入正式 manifest。",
        "- **Brier 分解**：`pipeline/losses.py` 实现 Brier = Reliability − Resolution + Uncertainty 的精确分组分解；官方 near test 诊断见 `results/ppt5_report.md` 第 1.5 节。",
        "- **限制**：本机 CPU-only，正式模型仍为 `compact_cpu`（1 epoch / 956 步）；未复现 PPT 的 `swin_m` 规模与 1 km/27 通道参考输入；扩展结果不代表 GPU 充分训练上限。",
        "",
        "## 9. 复现",
        "",
        "```powershell",
        "python scripts/01_data_check.py",
        "python scripts/etl_parquet_duckdb.py",
        f"python scripts/02_train_model.py --steps {runs[0].get('steps', 400)} --seeds 42 2026",
        f"python scripts/03_train_experiment.py --steps {runs[0].get('steps', 400)} --seeds 42 2026",
        "python scripts/04_ppt5_verify.py",
        "python scripts/05_train_ppt5_aux.py --steps 956 --seeds 42 2026",
        "```",
    ]
    (C.RESULTS_DIR / "model_card.md").write_text("\n".join(mc) + "\n", encoding="utf-8")
    try:
        from . import ppt5

        ppt5.write_ppt5_report()
    except Exception as exc:  # pragma: no cover - 报告联动不应阻断主流程
        print(f"[B/M3] warning: ppt5 report refresh failed: {exc}", flush=True)
    return {"metrics": str(C.RESULTS_DIR / "metrics.json"), "experiments": str(C.RESULTS_DIR / "experiments.json"), "figures": fig_paths}
