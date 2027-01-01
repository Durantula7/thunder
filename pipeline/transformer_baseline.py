"""PPT P22–P26 的 2 层 4 头因果 Transformer Encoder 真实训练基准（near）。

输入：[B, 24, 27, 65, 71] → 补 72×72 → 每帧 8×8 patch → 81 token/帧 → 共 1,944 token。
Token 顺序按帧优先；注意力 mask 只允许同一帧及更早帧（帧级因果掩码）。
取最后一帧的 81 个空间 token 解码回 65×71，输出 near 的 2 个概率图。

该模型用于 PPT 第 5 章模型族对照，不替代正式 Swin+MoE 主干。
"""
from __future__ import annotations

import math
import shutil
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config as C
from . import data_prep as D
from . import m3
from . import swin_m_train as T
from .utils import now_iso, write_json


@dataclass(frozen=True)
class TransformerConfig:
    name: str = "transformer_2l4h"
    in_channels: int = 27
    time_steps: int = 24
    pad_to: int = 72
    patch_size: int = 8
    d_model: int = 128
    num_heads: int = 4
    num_layers: int = 2
    ffn_dim: int = 512
    dropout: float = 0.1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TransformerTrainSpec:
    seed: int = 42
    epochs: int = 20
    batch_size: int = 4
    eval_batch_size: int = 8
    grad_accum: int = 2
    lr: float = 5e-4
    weight_decay: float = 0.05
    warmup_frac: float = 0.05
    grad_clip: float = 1.0
    patience: int = 5
    device: str = "cuda"
    precision: str = "bf16"
    num_workers: int = 4
    dropout: float = 0.1
    release_version: str = T.RELEASE_VERSION_DEFAULT
    max_steps_per_epoch: int = 0
    train_limit: int = 0
    val_limit: int = 0
    test_limit: int = 0

    @property
    def run_id(self) -> str:
        return f"transformer2l4h__near__seed{self.seed}"

    @property
    def model_version(self) -> str:
        return f"near-transformer2l4h-seed{self.seed}"


def specs_from_args(args) -> list[TransformerTrainSpec]:
    return [
        TransformerTrainSpec(
            seed=int(seed),
            epochs=int(args.epochs),
            batch_size=int(args.batch_size),
            grad_accum=int(args.grad_accum),
            lr=float(args.lr),
            weight_decay=float(args.weight_decay),
            dropout=float(args.dropout),
            patience=int(args.patience),
            device=args.device,
            precision=args.precision,
            num_workers=int(args.num_workers),
            release_version=args.release_version,
            max_steps_per_epoch=int(args.max_steps_per_epoch),
            train_limit=int(getattr(args, "train_limit", 0)),
            val_limit=int(getattr(args, "val_limit", 0)),
            test_limit=int(getattr(args, "test_limit", 0)),
        )
        for seed in args.seeds
    ]


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.d_model, self.num_heads = d_model, num_heads
        self.head_dim = d_model // num_heads
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        frame_ids: torch.Tensor,
        *,
        return_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # 帧级因果掩码：key 帧号 <= query 帧号
        causal = frame_ids[None, :] <= frame_ids[:, None]  # [N,N] bool
        scores = scores.masked_fill(~causal[None, None, :, :], -1e4)
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, N, D)
        return self.proj(out), (attn if return_attn else None)


class TransformerBlock(nn.Module):
    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg.d_model, cfg.num_heads, cfg.dropout)
        self.norm2 = nn.LayerNorm(cfg.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.ffn_dim),
            nn.GELU(),
            nn.Linear(cfg.ffn_dim, cfg.d_model),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x: torch.Tensor, frame_ids: torch.Tensor, *, return_attn: bool = False):
        a, attn = self.attn(self.norm1(x), frame_ids, return_attn=return_attn)
        x = x + a
        x = x + self.ffn(self.norm2(x))
        return x, attn


class Transformer2L4H(nn.Module):
    def __init__(self, cfg: TransformerConfig, num_outputs: int) -> None:
        super().__init__()
        self.config = cfg
        self.num_outputs = int(num_outputs)
        if cfg.d_model % cfg.num_heads:
            raise ValueError("d_model 必须能被 num_heads 整除")
        self.patch_embed = nn.Conv2d(cfg.in_channels, cfg.d_model, kernel_size=cfg.patch_size, stride=cfg.patch_size)
        grid = cfg.pad_to // cfg.patch_size  # 9
        self.grid = grid
        self.tokens_per_frame = grid * grid  # 81
        self.num_tokens = cfg.time_steps * self.tokens_per_frame  # 1944
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_tokens, cfg.d_model))
        self.temporal_embed = nn.Parameter(torch.zeros(1, cfg.time_steps, cfg.d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.temporal_embed, std=0.02)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.num_layers)])
        self.norm = nn.LayerNorm(cfg.d_model)
        # 最后一帧 9×9 token → 36×36 → 72×72 → 65×71
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(cfg.d_model, 64, kernel_size=4, stride=4),
            nn.GELU(),
            nn.ConvTranspose2d(64, 64, kernel_size=2, stride=2),
            nn.GELU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.head = nn.Conv2d(64, self.num_outputs, kernel_size=1)
        frame_ids = torch.arange(cfg.time_steps).repeat_interleave(self.tokens_per_frame)
        self.register_buffer("frame_ids", frame_ids, persistent=False)

    def parameter_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def forward(
        self,
        x: torch.Tensor,
        *,
        return_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor] | None]:
        if x.dim() != 5:
            raise ValueError("输入必须为 [B,T,C,H,W]")
        B, T, Cdim, H, W = x.shape
        cfg = self.config
        if T != cfg.time_steps or Cdim != cfg.in_channels:
            raise ValueError(f"输入时间/通道不匹配: 期望 T={cfg.time_steps}, C={cfg.in_channels}")
        pad_b = cfg.pad_to - H
        pad_r = cfg.pad_to - W
        x_pad = F.pad(x, (0, pad_r, 0, pad_b)) if (pad_b or pad_r) else x
        xf = x_pad.reshape(B * T, Cdim, cfg.pad_to, cfg.pad_to)
        pe = self.patch_embed(xf)  # [B*T, d, 9, 9]
        tokens = pe.flatten(2).transpose(1, 2).reshape(B, T, self.tokens_per_frame, cfg.d_model)
        tokens = tokens.reshape(B, T * self.tokens_per_frame, cfg.d_model)
        tokens = tokens + self.pos_embed + self.temporal_embed.repeat_interleave(self.tokens_per_frame, dim=1)
        tokens = self.drop(tokens)
        attns: list[torch.Tensor] | None = [] if return_attn else None
        for blk in self.blocks:
            tokens, attn = blk(tokens, self.frame_ids, return_attn=return_attn)
            if attns is not None and attn is not None:
                attns.append(attn)
        tokens = self.norm(tokens)
        last = tokens[:, -self.tokens_per_frame :, :]  # 取最后一帧的 81 token
        f = last.transpose(1, 2).reshape(B, cfg.d_model, self.grid, self.grid)
        f = self.decoder(f)  # [B,64,72,72]
        logits = self.head(f[:, :, :H, :W])
        aux = logits.new_zeros(())
        return logits, aux, attns

    def forward_with_attn(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        logits, _aux, attns = self.forward(x, return_attn=True)
        return logits, attns or []


@torch.no_grad()
def predict_probs_transformer(
    model: Transformer2L4H,
    feature_path: Path,
    frames: Sequence[int],
    *,
    device: str,
    batch_size: int = 4,
    num_workers: int = 2,
) -> np.ndarray:
    model.eval()
    loader = torch.utils.data.DataLoader(
        T.FeatureOnlyDataset(feature_path, frames),
        batch_size=batch_size,
        shuffle=False,
        num_workers=int(num_workers),
        persistent_workers=False,
    )
    outs = []
    for x in loader:
        x = x.to(device)
        logits, _aux, _ = model(x)
        outs.append(torch.sigmoid(logits.float()).cpu().numpy().astype(np.float32))
    return np.concatenate(outs, axis=0).astype(np.float32) if outs else np.empty((0, model.num_outputs, C.ROWS, C.COLS), np.float32)


def train_and_evaluate_transformer(
    spec: TransformerTrainSpec,
    split: dict[str, Any],
    *,
    feature_path: Path,
    force: bool = False,
) -> dict[str, Any]:
    rdir = T.release_results_dir(spec.release_version)
    runs_out = rdir / "transformer_runs"
    runs_out.mkdir(parents=True, exist_ok=True)
    summary_path = runs_out / f"{spec.run_id}.json"
    if summary_path.exists() and not force:
        return T.read_json(summary_path)
    run_dir = T.swin_work_root() / spec.run_id
    if run_dir.exists() and force:
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    device = T.resolve_device(spec.device)
    spec = replace(spec, device=device)
    T.set_seed(spec.seed)
    if device.startswith("cuda"):
        torch.backends.cudnn.benchmark = True
    cfg = TransformerConfig(dropout=spec.dropout)
    T.set_seed(spec.seed)
    model = Transformer2L4H(cfg, 2).to(device)
    train_frames = list(split["train"]); val_frames = list(split["val"]); test_frames = list(split["test"])
    if spec.train_limit:
        train_frames = train_frames[: spec.train_limit]
    if spec.val_limit:
        val_frames = val_frames[: spec.val_limit]
    if spec.test_limit:
        test_frames = test_frames[: spec.test_limit]
    resources = D.make_resources("near")
    labels = resources.labels
    del resources
    train_loader = T._make_train_loader('near', train_frames, batch_size=spec.batch_size, seed=spec.seed, num_workers=spec.num_workers)
    steps_per_epoch = len(train_loader)
    if spec.max_steps_per_epoch:
        steps_per_epoch = min(steps_per_epoch, spec.max_steps_per_epoch)
    opt_steps_per_epoch = max(1, math.ceil(steps_per_epoch / max(1, spec.grad_accum)))
    total_opt_steps = max(1, opt_steps_per_epoch * spec.epochs)
    warmup_steps = int(total_opt_steps * spec.warmup_frac) if spec.warmup_frac > 0 else 0
    opt_kwargs = dict(lr=spec.lr, weight_decay=spec.weight_decay)
    if device.startswith("cuda"):
        opt_kwargs["fused"] = True
    opt = torch.optim.AdamW(model.parameters(), **opt_kwargs)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = min(1.0, max(0.0, (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda") if (spec.precision == "fp16" and device.startswith("cuda")) else None
    history = []
    best_val = float("inf"); best_epoch = 0; bad = 0
    best_path = run_dir / "model_best.pt"; last_path = run_dir / "model_last.pt"
    t_start = time.perf_counter()
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, spec.epochs + 1):
        model.train(); ep_t0 = time.perf_counter(); run_loss_t = None; counted = 0
        opt.zero_grad(set_to_none=True); pending = 0
        for step, (x, y) in enumerate(train_loader):
            if spec.max_steps_per_epoch and step >= spec.max_steps_per_epoch:
                break
            x = x.to(device, non_blocking=True); y = y.to(device, non_blocking=True).float()
            with T._autocast(device, spec.precision):
                logits, _aux, _ = model(x)
                loss = F.binary_cross_entropy_with_logits(logits, y)
                scaled = loss / float(spec.grad_accum)
            if scaler is not None:
                scaler.scale(scaled).backward()
            else:
                scaled.backward()
            pending += 1; counted += 1; run_loss_t = loss.detach() if run_loss_t is None else run_loss_t + loss.detach()
            if pending >= spec.grad_accum or (step + 1) >= steps_per_epoch:
                if scaler is not None:
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), spec.grad_clip)
                if scaler is not None:
                    scaler.step(opt); scaler.update()
                else:
                    opt.step()
                opt.zero_grad(set_to_none=True); sched.step(); pending = 0
        train_sec = time.perf_counter() - ep_t0
        # val loss
        model.eval(); total = 0.0; n = 0
        vloader = T._make_loader(feature_path, labels, val_frames, batch_size=spec.eval_batch_size, shuffle=False, seed=0, num_workers=0)
        with torch.no_grad():
            for x, y in vloader:
                x = x.to(device, non_blocking=True); y = y.to(device, non_blocking=True)
                with T._autocast(device, spec.precision):
                    logits, _aux, _ = model(x)
                    l = F.binary_cross_entropy_with_logits(logits.float(), y.float(), reduction="sum")
                total += float(l.detach().cpu()); n += int(y.numel())
        val_loss = total / max(1, n)
        improved = val_loss < best_val - 1e-7
        if improved:
            best_val = val_loss; best_epoch = epoch; bad = 0
            torch.save({"state_dict": model.state_dict(), "model_config": cfg.to_dict(), "num_outputs": 2, "seed": spec.seed}, best_path)
        else:
            bad += 1
        torch.save({"state_dict": model.state_dict(), "model_config": cfg.to_dict(), "num_outputs": 2, "seed": spec.seed}, last_path)
        history.append({"epoch": epoch, "steps": counted, "train_loss_mean": round(float(run_loss_t.cpu()) / max(1, counted), 6) if run_loss_t is not None else 0.0, "val_bce_loss": round(val_loss, 8), "is_best": bool(improved), "epoch_seconds": round(train_sec, 3)})
        print(f"[transformer] {spec.run_id} epoch {epoch}/{spec.epochs} loss={history[-1]['train_loss_mean']:.4f} val={val_loss:.6f} best={best_epoch} {train_sec:.1f}s", flush=True)
        if bad >= spec.patience:
            break
    train_seconds = round(time.perf_counter() - t_start, 3)
    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"]); model.eval()
    shutil.copy2(best_path, run_dir / "model.pt")
    for _tmp in (best_path, last_path):
        _tmp.unlink(missing_ok=True)
    val_raw = predict_probs_transformer(model, feature_path, val_frames, device=device, batch_size=spec.eval_batch_size, num_workers=0)
    val_labels = np.asarray(labels[val_frames], dtype=np.uint8)
    calibrators, thresholds, calib_summary = m3.fit_calibrators_and_thresholds(val_raw, val_labels, product="near", seed=spec.seed)
    import joblib
    joblib.dump({"calibrators": calibrators, "thresholds": thresholds, "methods": [c.method for c in calibrators]}, run_dir / "calibration.joblib")
    write_json(run_dir / "calibration.json", calib_summary)
    val_items = m3.evaluate_frames(val_raw, val_labels, calibrators, thresholds, product="near", model_version=spec.model_version, split_name="val")
    write_json(run_dir / "test_freeze.json", {"run_id": spec.run_id, "model_version": spec.model_version, "thresholds": [round(float(t), 6) for t in thresholds], "calibration_methods": [c.method for c in calibrators], "frozen_at": now_iso(), "note": "test 冻结文件在访问 test 标签/概率前写入"})
    test_raw = predict_probs_transformer(model, feature_path, test_frames, device=device, batch_size=spec.eval_batch_size, num_workers=0)
    test_labels = np.asarray(labels[test_frames], dtype=np.uint8)
    test_items = m3.evaluate_frames(test_raw, test_labels, calibrators, thresholds, product="near", model_version=spec.model_version, split_name="test")
    write_json(run_dir / "test_access_log.json", {"run_id": spec.run_id, "accessed_at": now_iso(), "test_frames": len(test_frames), "after_freeze": True, "access_purpose": "仅最终报告；冻结前未读取 test"})
    # 因果注意力核验（最后一个 batch 或单独一次小输入）
    with torch.no_grad():
        xchk = next(iter(T._make_loader(feature_path, labels, [train_frames[0]], batch_size=1, shuffle=False, seed=0, num_workers=0)))[0].to(device)
        _logits, attns = model.forward_with_attn(xchk)
        frame_ids = torch.arange(cfg.time_steps, device=device).repeat_interleave(model.tokens_per_frame)
        future_mask = frame_ids[None, :] > frame_ids[:, None]
        max_future = max(float(a.masked_select(future_mask[None, None].expand_as(a)).abs().max().cpu()) for a in attns)
        max_row_err = max(float((a.sum(dim=-1) - 1).abs().max().cpu()) for a in attns)
    peak_alloc = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if device.startswith("cuda") else None
    peak_res = round(torch.cuda.max_memory_reserved() / (1024 * 1024), 1) if device.startswith("cuda") else None
    summary = {
        "run_id": spec.run_id, "product": "near", "variant": "transformer_2l4h", "changed_variable": "模型族：2 层 4 头因果 Transformer Encoder（PPT P22–P26）",
        "seed": spec.seed, "official": False, "model_version": spec.model_version, "model_preset": cfg.name, "model_config": cfg.to_dict(),
        "device": device, "device_info": T.device_info(device), "precision": spec.precision, "num_workers": spec.num_workers,
        "epochs_configured": spec.epochs, "epochs_run": len(history), "batch_size": spec.batch_size, "grad_accum": spec.grad_accum,
        "learning_rate": spec.lr, "weight_decay": spec.weight_decay, "dropout": spec.dropout, "parameter_count": model.parameter_count(),
        "train_seconds": train_seconds, "inference_ms_per_frame": round((time.perf_counter() - t_start) / max(1, len(val_frames) + len(test_frames)) * 1000.0, 3),
        "best_epoch": best_epoch, "best_val_bce": round(best_val, 8), "history": history,
        "tokens": int(model.num_tokens), "tokens_per_frame": int(model.tokens_per_frame),
        "causal_check": {"max_future_attention_abs": max_future, "max_row_sum_error": max_row_err},
        "thresholds": [round(float(t), 6) for t in thresholds], "calibration_methods": [c.method for c in calibrators],
        "calibration_comparison": calib_summary, "val_macro": m3.macro_average(val_items, "val"), "test_macro": m3.macro_average(test_items, "test"),
        "metrics": val_items + test_items, "peak_gpu_allocated_mb": peak_alloc, "peak_gpu_reserved_mb": peak_res,
        "run_dir": str(run_dir), "generated_at": now_iso(),
        "note": "PPT 第 5 章 Transformer 结构真实训练对照；不进入正式 artifacts。",
    }
    write_json(summary_path, summary)
    write_json(run_dir / "config.json", {"spec": asdict(spec), "model_config": cfg.to_dict(), "parameter_count": model.parameter_count(), "history": history})
    del model, opt
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return summary
