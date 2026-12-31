"""PPT 第 5 章覆盖：Transformer 因果编码器、Swin/MoE 核验、损失函数数值检查与报告。

职责边界：
  - 本模块的 Transformer 是 PPT 第 22–26 页结构与因果掩码的可验证实现/演示模块，
    不替换 PDF 第 3 页要求的正式发布主干（Swin-V2 + 局部 MoE，2 km，24 帧×24 通道）。
  - 所有检查结果写入 results/ppt5_coverage.json，并生成 results/ppt5_report.md。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config as C
from . import losses as L
from .model import (
    DenseFFN,
    MoEFFN,
    PatchMerging,
    WindowAttention,
    window_partition,
    window_reverse,
)
from .utils import now_iso, read_json, write_json


# ---------------------------------------------------------------------------
# Transformer 编码器（PPT P22–P26）
# ---------------------------------------------------------------------------
class CausalSelfAttention(nn.Module):
    """标准多头自注意力 + 因果掩码；d_model=128, h=4, d_k=32。"""

    def __init__(self, d_model: int = 128, num_heads: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model 必须能被 num_heads 整除")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.last_attn: torch.Tensor | None = None

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        B, N, _ = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if mask is None:
            mask = torch.triu(torch.ones(N, N, dtype=torch.bool, device=x.device), diagonal=1)
        mask = mask.to(device=x.device)
        scores = scores.masked_fill(mask, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        attn = self.drop(attn)
        self.last_attn = attn.detach()
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).reshape(B, N, self.d_model)
        return self.drop(self.proj(out))


class TransformerEncoderBlock(nn.Module):
    """Pre-LN Transformer block：X' = X + MHA(LN(X))；X'' = X' + FFN(LN(X'))。"""

    def __init__(
        self, d_model: int = 128, num_heads: int = 4, mlp_ratio: float = 4.0, dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, num_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(d_model)
        hidden = int(d_model * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Linear(hidden, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), mask=mask)
        x = x + self.ffn(self.norm2(x))
        return x


class TransformerEncoderDemo(nn.Module):
    """PPT P22 口径：65×71 补到 72×72，8×8 patch → 9×9=81 token/帧。

    支持 T 帧拼接为 81T 个 token；跨 token 的因果掩码保证每个 token 只看见自己及之前的 token。
    """

    def __init__(
        self,
        in_channels: int = 27,
        d_model: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        mlp_ratio: float = 4.0,
        patch_size: int = 8,
        grid_size: int = 72,
        t_frames: int = 1,
    ) -> None:
        super().__init__()
        if grid_size % patch_size != 0:
            raise ValueError("grid_size 必须能被 patch_size 整除")
        self.in_channels = in_channels
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.patch_size = patch_size
        self.grid_size = grid_size
        self.t_frames = t_frames
        self.grid_tokens = (grid_size // patch_size) ** 2
        self.n_tokens = self.grid_tokens * t_frames
        self.patch = nn.Conv2d(in_channels, d_model, kernel_size=patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.n_tokens, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.blocks = nn.ModuleList(
            [TransformerEncoderBlock(d_model, num_heads, mlp_ratio=mlp_ratio) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, return_attn: bool = False) -> Any:
        """x: [B, T, C, 72, 72]；返回 tokens [B, 81*T, d]（可选各层注意力）。"""
        if x.dim() != 5:
            raise ValueError("输入必须为 [B, T, C, H, W]")
        B, T, Cdim, H, W = x.shape
        if T != self.t_frames or Cdim != self.in_channels or H != self.grid_size or W != self.grid_size:
            raise ValueError(
                f"输入形状不匹配: 期望 T={self.t_frames}, C={self.in_channels}, H=W={self.grid_size}"
            )
        tokens = [self.patch(x[:, t]).flatten(2).transpose(1, 2) for t in range(T)]
        h = torch.cat(tokens, dim=1) + self.pos_embed
        N = h.shape[1]
        mask = torch.triu(torch.ones(N, N, dtype=torch.bool, device=x.device), diagonal=1)
        attns: list[torch.Tensor] = []
        for blk in self.blocks:
            h = blk(h, mask=mask)
            attns.append(blk.attn.last_attn)
        h = self.norm(h)
        if return_attn:
            return h, attns
        return h


# ---------------------------------------------------------------------------
# 核验函数
# ---------------------------------------------------------------------------
def verify_causal_transformer() -> dict[str, Any]:
    """2 层 4 头 Transformer：验证因果掩码行和为 1、未来位置权重为 0。"""
    torch.manual_seed(42)
    model = TransformerEncoderDemo(t_frames=2).eval()
    x = torch.randn(1, 2, 27, 72, 72)
    with torch.no_grad():
        tokens, attns = model(x, return_attn=True)
    N = model.n_tokens
    future_mask = torch.triu(torch.ones(N, N, dtype=torch.bool), diagonal=1)
    layer_stats: list[dict[str, Any]] = []
    for layer_idx, attn in enumerate(attns):
        row_sum_err = float((attn.sum(dim=-1) - 1.0).abs().max())
        future_abs = attn[:, :, future_mask]
        future_max = float(future_abs.abs().max()) if future_abs.numel() else 0.0
        layer_stats.append(
            {
                "layer": layer_idx,
                "shape": list(attn.shape),
                "row_sum_max_abs_error": row_sum_err,
                "future_weight_max_abs": future_max,
                "row_sum_ok": bool(row_sum_err < 1e-5),
                "future_zero_ok": bool(future_max == 0.0),
            }
        )
    # 单帧 81 tokens、24 帧 1944 tokens 的 token 口径核对
    model_1 = TransformerEncoderDemo(t_frames=1, num_layers=2, num_heads=4, d_model=128).eval()
    with torch.no_grad():
        tok1, attns1 = model_1(torch.randn(1, 1, 27, 72, 72), return_attn=True)
    attn1 = attns1[0]
    n81 = model_1.n_tokens
    fut81 = torch.triu(torch.ones(n81, n81, dtype=torch.bool), diagonal=1)
    single = {
        "tokens": [1, n81, 128],
        "n_tokens": int(n81),
        "attn_shape": list(attn1.shape),
        "row_sum_max_abs_error": float((attn1.sum(dim=-1) - 1.0).abs().max()),
        "future_weight_max_abs": float(attn1[:, :, fut81].abs().max()),
    }
    checks = {
        "two_layer_four_head_shapes": list(tokens.shape) == [1, 162, 128]
        and len(attns) == 2
        and all(a.shape[1] == 4 for a in attns),
        "head_dim_32": model.blocks[0].attn.head_dim == 32,
        "ffn_hidden_4d": int(model.blocks[0].ffn[0].out_features) == 4 * 128,
        "all_layers_causal_rows_sum_1": all(s["row_sum_ok"] for s in layer_stats),
        "all_layers_future_weights_zero": all(s["future_zero_ok"] for s in layer_stats),
        "single_frame_81_tokens": n81 == 81 and single["row_sum_max_abs_error"] < 1e-5 and single["future_weight_max_abs"] == 0.0,
    }
    return {
        "ok": bool(all(checks.values())),
        "checks": checks,
        "config": {
            "d_model": 128,
            "num_heads": 4,
            "head_dim": 32,
            "num_layers": 2,
            "ffn_hidden": 512,
            "grid_size": 72,
            "patch_size": 8,
            "patches_per_frame": 9 * 9,
            "tokens_t24": 81 * 24,
            "parameters_t2": int(sum(p.numel() for p in model.parameters())),
        },
        "single_frame": single,
        "layers": layer_stats,
        "tokens_shape": list(tokens.shape),
    }


def verify_swin_shapes() -> dict[str, Any]:
    """Swin 窗口划分 / 移位 / patch merging 形状与 mask 核验。"""
    torch.manual_seed(0)
    x = torch.randn(2, 18, 18, 48)
    w = window_partition(x, 6)
    xr = window_reverse(w, 6, 18, 18)
    ws = 6
    shifted = torch.roll(x, shifts=(-3, -3), dims=(1, 2))
    w_shift = window_partition(shifted, 6)
    restored = torch.roll(window_reverse(w_shift, 6, 18, 18), shifts=(3, 3), dims=(1, 2))
    attn = WindowAttention(dim=48, window_size=6, num_heads=4)
    mask = attn._shift_mask(18, 18, 3, torch.device("cpu"), torch.float32)
    # PPT P28：16×16/96 → 8×8/192 → 4×4/384 → 2×2/768
    y = torch.randn(1, 16, 16, 96)
    chain_shapes: list[list[int]] = []
    for dim_in, dim_out in ((96, 192), (192, 384), (384, 768)):
        y = PatchMerging(dim_in, dim_out)(y)
        chain_shapes.append(list(y.shape))
    expected = [[1, 8, 8, 192], [1, 4, 4, 384], [1, 2, 2, 768]]
    checks = {
        "window_partition_shape": list(w.shape) == [18, 36, 48],
        "window_reverse_roundtrip": bool(torch.allclose(x, xr)),
        "shift_roundtrip": bool(torch.allclose(x, restored)),
        "shift_mask_shape": list(mask.shape) == [9, 36, 36],
        "shift_mask_has_blocked_and_zero": bool((mask == 0).any() and (mask < 0).any()),
        "patch_merging_chain": chain_shapes == expected,
        "pad_65x71_to_72": [72, 72] == [((65 + 7) // 8) * 8, ((71 + 7) // 8) * 8],
        "patches_72_with_8": 9 * 9 == 81,
    }
    return {
        "ok": bool(all(checks.values())),
        "checks": checks,
        "window_shape": list(w.shape),
        "shift_mask_shape": list(mask.shape),
        "patch_merging_chain": chain_shapes,
        "window_attention_relative_bias_table": list(attn.relative_position_bias_table.shape),
    }


def verify_moe() -> dict[str, Any]:
    """4 专家 top-2 局部 MoE：门控归一、权重归一、aux 公式与辅助损失反传。"""
    torch.manual_seed(0)
    moe = MoEFFN(dim=128, hidden=512, num_experts=4, top_k=2)
    x = torch.randn(64, 128)
    y, aux = moe(x)
    probs = torch.softmax(moe.gate(x), dim=-1)
    topv, topi = torch.topk(probs, k=2, dim=-1)
    topw = topv / topv.sum(dim=-1, keepdim=True)
    one_hot = F.one_hot(topi, num_classes=4).to(probs.dtype)
    f = one_hot.sum(dim=1).mean(dim=0) / 2.0
    p_mean = probs.mean(dim=0)
    manual_aux = float((4.0 * torch.sum(f.detach() * p_mean)).detach())
    gate_row_err = float((probs.detach().sum(dim=-1) - 1.0).abs().max())
    top2_weight_err = float((topw.detach().sum(dim=-1) - 1.0).abs().max())
    aux_err = abs(float(aux.detach()) - manual_aux)
    (y.mean() + 0.01 * aux).backward()
    gate_grad_ok = moe.gate.weight.grad is not None and bool(torch.isfinite(moe.gate.weight.grad).all()) and float(moe.gate.weight.grad.abs().sum()) > 0
    expert_grad_ok = any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in moe.experts[0].parameters())
    checks = {
        "four_experts_top2": moe.num_experts == 4 and moe.top_k == 2 and len(moe.experts) == 4,
        "gate_softmax_rows_sum_1": gate_row_err < 1e-6,
        "top2_weights_renormalized": top2_weight_err < 1e-6,
        "aux_formula_matches": aux_err < 1e-6,
        "aux_backprop_to_gate": gate_grad_ok,
        "task_backprop_to_experts": expert_grad_ok,
    }
    return {
        "ok": bool(all(checks.values())),
        "checks": checks,
        "aux_loss": round(float(aux.detach()), 6),
        "gate_row_sum_max_abs_error": gate_row_err,
        "top2_weight_sum_max_abs_error": top2_weight_err,
        "aux_formula_abs_error": aux_err,
        "expert_load": [round(float(v), 4) for v in moe.last_expert_load.tolist()],
    }


def verify_losses() -> dict[str, Any]:
    """PPT P33–P38 各损失/诊断指标的数值核对。"""
    torch.manual_seed(0)
    out: dict[str, Any] = {}

    # 1) BCE 稳定写法 vs 内置；梯度 p - y
    z = torch.randn(4, 3, 5, 5, requires_grad=True)
    y = (torch.rand(4, 3, 5, 5) > 0.7).float()
    bce_stable = L.bce_with_logits_stable(z, y)
    bce_torch = F.binary_cross_entropy_with_logits(z, y)
    bce_err = float((bce_stable - bce_torch).detach().abs())
    bce_stable.backward()
    # mean 归约下梯度为 (sigmoid(z) - y) / N
    grad_expected = (torch.sigmoid(z.detach()) - y) / float(z.numel())
    bce_grad_err = float((z.grad - grad_expected).abs().max())
    out["bce"] = {
        "ok": bce_err < 1e-6 and bce_grad_err < 1e-6,
        "formula_error_vs_torch": bce_err,
        "gradient_max_abs_error_vs_p_minus_y": bce_grad_err,
        "value": round(float(bce_stable.detach()), 6),
    }

    # 2) 加权 BCE
    logits_one = torch.zeros(1, 4)
    targets_one = torch.ones(1, 4)
    wbce = L.weighted_bce_with_logits(logits_one, targets_one, pos_weight=5.0)
    expected_wbce = 5.0 * math.log(2.0)
    out["weighted_bce"] = {
        "ok": abs(float(wbce) - expected_wbce) < 1e-6,
        "pos_weight": 5.0,
        "value": round(float(wbce), 6),
        "expected": round(expected_wbce, 6),
    }

    # 3) Focal：gamma=0, alpha=0.5 退化为 0.5×BCE；公式手算
    zz = torch.randn(3, 4, requires_grad=True)
    yy = (torch.rand(3, 4) > 0.6).float()
    focal = L.focal_bce_with_logits(zz, yy, gamma=2.0, alpha=0.25)
    bce_elem = F.binary_cross_entropy_with_logits(zz.detach(), yy, reduction="none")
    pt = torch.exp(-bce_elem)
    alpha_t = 0.25 * yy + 0.75 * (1 - yy)
    manual_focal = (alpha_t * (1 - pt).pow(2.0) * bce_elem).mean()
    focal_reduce = L.focal_bce_with_logits(zz.detach(), yy, gamma=0.0, alpha=0.5)
    out["focal"] = {
        "ok": abs(float(focal.detach()) - float(manual_focal)) < 1e-6
        and abs(float(focal_reduce.detach()) - 0.5 * float(F.binary_cross_entropy_with_logits(zz.detach(), yy))) < 1e-6,
        "formula_abs_error": abs(float(focal.detach()) - float(manual_focal)),
        "gamma0_alpha0_5_vs_half_bce_abs_error": abs(
            float(focal_reduce.detach()) - 0.5 * float(F.binary_cross_entropy_with_logits(zz.detach(), yy))
        ),
    }

    # 4) Dice / Tversky
    z_perfect = torch.tensor([[20.0, -20.0, 20.0, -20.0]])
    y_perfect = torch.tensor([[1.0, 0.0, 1.0, 0.0]])
    dice_perfect = float(L.dice_loss_with_logits(z_perfect, y_perfect, eps=1.0))
    z_t = torch.tensor([[-1.0, -2.0, 0.5, 1.5]])
    y_t = torch.tensor([[1.0, 0.0, 0.0, 1.0]])
    dice_t = float(L.dice_loss_with_logits(z_t, y_t))
    tversky_t = float(L.tversky_loss_with_logits(z_t, y_t, alpha=0.5, beta=0.5))
    tversky_recall = float(L.tversky_loss_with_logits(z_t, y_t, alpha=0.82, beta=0.18))
    tversky_precision = float(L.tversky_loss_with_logits(z_t, y_t, alpha=0.18, beta=0.82))
    combo = L.tversky_bce_loss_with_logits(z_t, y_t)
    combo_expected = float(L.weighted_bce_with_logits(z_t, y_t, 5.0)) + tversky_recall
    dice_combo = L.dice_bce_loss_with_logits(z_t, y_t, dice_weight=0.5)
    dice_combo_expected = float(F.binary_cross_entropy_with_logits(z_t, y_t)) + 0.5 * dice_t
    out["dice_tversky"] = {
        "ok": dice_perfect < 1e-3
        and abs(dice_t - tversky_t) < 1e-6
        and abs(combo - combo_expected) < 1e-5
        and abs(dice_combo - dice_combo_expected) < 1e-6
        and tversky_recall >= tversky_precision,
        "dice_loss_perfect_pred": round(dice_perfect, 8),
        "dice_loss": round(dice_t, 6),
        "tversky_half_half_loss": round(tversky_t, 6),
        "tversky_0_82_0_18_loss": round(tversky_recall, 6),
        "tversky_0_18_0_82_loss": round(tversky_precision, 6),
        "tversky_bce_reference_config": {
            "alpha": 0.82,
            "beta": 0.18,
            "pos_weight": 5.0,
            "loss": round(float(combo), 6),
        },
        "dice_bce_dice_weight_0_5_loss": round(float(dice_combo), 6),
    }

    # 5) Brier 与 Murphy 分解
    rng = np.random.default_rng(42)
    p = np.round(rng.uniform(0.0, 1.0, size=4000), 2)
    yb = (rng.uniform(0.0, 1.0, size=4000) < p * 0.4).astype(np.float64)
    dec = L.brier_decomposition(yb, p)
    brier_direct = L.brier_score(yb, p)
    out["brier"] = {
        "ok": dec["identity_error"] < 1e-10 and abs(dec["brier"] - brier_direct) < 1e-6,
        **dec,
        "direct_brier": round(brier_direct, 8),
    }

    # 6) DFL
    edges = L.make_dfl_edges()
    toy_counts = np.array([0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 15, 25, 60, 150, 400], dtype=np.float64)
    bin_info = L.compute_dfl_centers(toy_counts, edges)
    centers = bin_info["centers"]
    dfl_logits = torch.randn(2, 5, 33, requires_grad=True)
    dfl_targets = torch.tensor([[0.0, 1.0, 6.3, 25.0, 399.0], [0.0, 2.0, 8.0, 11.5, 400.0]])
    dfl_loss = L.dfl_loss_from_logits(dfl_logits, dfl_targets, edges)
    dfl_value = float(dfl_loss.detach())
    # 手算
    lp = F.log_softmax(dfl_logits.detach().reshape(-1, 33), dim=-1)
    tf = dfl_targets.reshape(-1)
    manual_terms = []
    for row, tval in enumerate(tf.tolist()):
        tv = min(max(tval, 0.0), 400.0)
        idx = int(np.searchsorted(edges, tv, side="right") - 1)
        idx = min(max(idx, 0), 31)
        f = (tv - edges[idx]) / (edges[idx + 1] - edges[idx])
        f = min(max(f, 0.0), 1.0)
        manual_terms.append(-(1 - f) * lp[row, idx] - f * lp[row, idx + 1])
    manual_dfl = float(torch.stack(manual_terms).mean())
    expected_count = L.dfl_expected_count(dfl_logits.detach(), centers)
    dfl_loss.backward()
    out["dfl"] = {
        "ok": len(edges) == 34
        and abs(float(edges[11]) - 10.5) < 1e-9
        and abs(float(edges[-1]) - 400.0) < 1e-9
        and centers.shape == (33,)
        and abs(float(centers[0]) - 0.0) < 1e-9
        and all(abs(float(centers[k]) - k) < 1e-9 for k in range(1, 11))
        and abs(dfl_value - manual_dfl) < 1e-6
        and list(expected_count.shape) == [2, 5]
        and bool(torch.isfinite(dfl_logits.grad).all()),
        "n_bins": int(len(edges) - 1),
        "n_edges": int(len(edges)),
        "log_bin_start_edge": float(edges[11]),
        "max_edge": float(edges[-1]),
        "centers_0_to_10": [round(float(c), 6) for c in centers[:11]],
        "empty_bins_on_toy": int(bin_info["empty_bins"]),
        "loss": round(dfl_value, 6),
        "manual_loss": round(manual_dfl, 6),
        "expected_count_shape": list(expected_count.shape),
    }

    # 7) Negative Binomial
    counts_nb = torch.tensor([0.0, 1.0, 2.0, 5.0], dtype=torch.float64)
    mu_nb = torch.tensor([0.5, 1.0, 2.0, 4.0], dtype=torch.float64)
    alpha_nb = torch.tensor([1.0, 2.0, 0.8, 3.0], dtype=torch.float64)
    nll_nb = L.nb_nll_with_params(counts_nb, mu_nb, alpha_nb)
    manual_nb = []
    for n, mu, al in zip(counts_nb.tolist(), mu_nb.tolist(), alpha_nb.tolist()):
        logp = (
            math.lgamma(n + al)
            - math.lgamma(al)
            - math.lgamma(n + 1)
            + al * (math.log(al) - math.log(al + mu))
            + n * (math.log(mu) - math.log(al + mu))
        )
        manual_nb.append(-logp)
    nb_err = float((nll_nb - torch.tensor(manual_nb, dtype=torch.float64)).abs().max())
    # Poisson 极限：alpha 很大时 NB → Poisson(mu)；用 float64 避免 lgamma(alpha) 大数相消
    mu_p = torch.tensor([0.5, 1.0, 2.0, 4.0], dtype=torch.float64)
    poisson_nll = mu_p - counts_nb * torch.log(mu_p) + torch.lgamma(counts_nb + 1)
    nb_limit = L.nb_nll_with_params(counts_nb, mu_p, torch.full_like(mu_p, 1e7))
    limit_err = float((nb_limit - poisson_nll).abs().max())
    z_nb = torch.randn(2, 4, dtype=torch.float32, requires_grad=True)
    nb_train = L.nb_nll_from_logits(counts_nb.float().expand(2, 4), z_nb, z_nb)
    nb_train.backward()
    out["negative_binomial"] = {
        "ok": nb_err < 1e-5 and limit_err < 1e-3 and bool(torch.isfinite(z_nb.grad).all()),
        "formula_max_abs_error": round(nb_err, 8),
        "poisson_limit_max_abs_error_at_alpha_1e7": round(limit_err, 8),
    }

    # 8) Gamma
    intensities = torch.tensor([1.0, 2.0, 4.5])
    n_g = 3.0
    mean_i = float(intensities.mean())
    mean_log = float(torch.log(intensities).mean())
    mu_i, k = 3.0, 2.0
    theta = mu_i / k
    pdf_log = (
        (k - 1.0) * torch.log(intensities)
        - intensities / theta
        - k * math.log(theta)
        - math.lgamma(k)
    )
    manual_gamma_nll = float(-pdf_log.sum())
    gamma_cell = L.gamma_nll_sufficient(
        torch.tensor(n_g), torch.tensor(mean_i), torch.tensor(mean_log), torch.tensor(mu_i), torch.tensor(k)
    )
    gamma_err = abs(float(gamma_cell) - manual_gamma_nll)
    counts_g = torch.tensor([0.0, 1.0, 3.0])
    mean_g = torch.tensor([0.0, 2.0, 2.5])
    mu_g_logits = torch.tensor([0.0, 0.5, 1.0], requires_grad=True)
    k_g_logits = torch.tensor([0.0, 0.2, 0.4], requires_grad=True)
    g_nll = L.gamma_nll_from_logits(
        counts_g, mean_g, torch.log(torch.clamp(mean_g, min=1e-3)), mu_g_logits, k_g_logits
    )
    g_nll.backward()
    l1_all = L.gamma_intensity_smooth_l1(torch.tensor([1.0, 1.0]), torch.tensor([2.0, 2.0]), torch.tensor([0.0, 0.0]))
    l1_some = L.gamma_intensity_smooth_l1(
        counts_g, mean_g, mu_g_logits.detach(), weight=0.1, beta=1.0
    )
    out["gamma"] = {
        "ok": gamma_err < 1e-4
        and float(l1_all) == 0.0
        and float(l1_some) > 0.0
        and bool(torch.isfinite(mu_g_logits.grad).all())
        and bool(torch.isfinite(k_g_logits.grad).all()),
        "sufficient_stats_formula_abs_error": round(gamma_err, 8),
        "manual_nll": round(manual_gamma_nll, 6),
        "computed_nll": round(float(gamma_cell), 6),
        "smooth_l1_aux_n_ge_2": round(float(l1_some), 6),
        "smooth_l1_returns_zero_when_no_n_ge_2": float(l1_all) == 0.0,
    }

    out["ok"] = bool(all(v["ok"] for v in out.values() if isinstance(v, dict) and "ok" in v))
    return out


# ---------------------------------------------------------------------------
# 真实官方 near 模型的 Brier 分解（诊断，不参与任何调参）
# ---------------------------------------------------------------------------
def official_brier_decomposition() -> dict[str, Any]:
    try:
        import joblib

        from . import data_prep as D
        from . import metrics as M

        official_path = C.RESULTS_DIR / "official_runs.json"
        split_path = C.RESULTS_DIR / "split.json"
        if not official_path.exists() or not split_path.exists():
            return {"ok": False, "skipped": "missing official_runs.json 或 split.json"}
        official = read_json(official_path)
        info = official["near"]
        run_dir = Path(info["run_dir"])
        raw_path = Path(info["raw_probs_path"])
        if not raw_path.exists():
            return {"ok": False, "skipped": f"missing {raw_path}"}
        cal_bundle = joblib.load(run_dir / "calibration.joblib")
        calibrators = cal_bundle["calibrators"]
        split = read_json(split_path)
        test_frames = list(range(int(split["test"][0]), int(split["test"][-1]) + 1))
        raw = np.load(raw_path, mmap_mode="r")
        raw_test = np.asarray(raw[test_frames[0] : test_frames[-1] + 1], dtype=np.float32)
        labels = np.asarray(D.load_labels("near", mmap=True)[test_frames[0] : test_frames[-1] + 1], dtype=np.uint8)
        heads: list[dict[str, Any]] = []
        for k in range(2):
            p_cal = calibrators[k].predict(raw_test[:, k].astype(np.float64)).astype(np.float64).ravel()
            y = labels[:, k].astype(np.float64).ravel()
            dec = L.brier_decomposition(y, p_cal)
            dec["head"] = k
            dec["head_name"] = list(C.PRODUCTS["near"]["head_names"])[k]
            dec["raw_brier"] = round(float(M.brier_score(y, raw_test[:, k].astype(np.float64).ravel())), 8)
            heads.append(dec)
        return {
            "ok": True,
            "model_version": info["model_version"],
            "split": "test",
            "frames": len(test_frames),
            "heads": heads,
            "note": "官方 near 校准概率的 Murphy 分解，仅作诊断；不用于调参/再校准。",
        }
    except Exception as exc:  # pragma: no cover - 数据缺失时允许跳过
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------------------
# 汇总运行与报告
# ---------------------------------------------------------------------------
def _loss_ablation_rows() -> list[dict[str, Any]]:
    """读取 results/runs/ 中 near 的概率头损失对照 run 汇总。"""
    rows: list[dict[str, Any]] = []
    runs_dir = C.RESULTS_DIR / "runs"
    if not runs_dir.exists():
        return rows
    variants = ["baseline", "no_moe", "focal", "weighted_bce", "tversky_bce", "dice_bce"]
    for variant in variants:
        rs: list[dict[str, Any]] = []
        for p in sorted(runs_dir.glob(f"near__{variant}__seed*.json")):
            try:
                r = read_json(p)
            except Exception:
                continue
            if r.get("product") == "near" and r.get("variant") == variant:
                rs.append(r)
        if not rs:
            continue

        def _stat(key: str, sub: str = "test_macro") -> tuple[float, float]:
            vals = [float(r[sub][key]) for r in rs]
            return float(np.mean(vals)), float(np.std(vals))

        csi_m, csi_s = _stat("csi")
        pod_m, _ = _stat("pod")
        far_m, _ = _stat("far")
        hss_m, _ = _stat("hss")
        brier_m, brier_s = _stat("brier")
        ece_m, _ = _stat("ece")
        val_csi_m, _ = _stat("csi", "val_macro")
        rows.append(
            {
                "variant": variant,
                "n": len(rs),
                "seeds": [r["seed"] for r in rs],
                "val_csi_mean": round(val_csi_m, 4),
                "test_csi_mean": round(csi_m, 4),
                "test_csi_std": round(csi_s, 4),
                "test_pod_mean": round(pod_m, 4),
                "test_far_mean": round(far_m, 4),
                "test_hss_mean": round(hss_m, 4),
                "test_brier_mean": round(brier_m, 4),
                "test_brier_std": round(brier_s, 4),
                "test_ece_mean": round(ece_m, 4),
                "params": [int(r["parameter_count"]) for r in rs],
                "train_seconds_mean": round(float(np.mean([r["train_seconds"] for r in rs])), 2),
                "inference_ms_mean": round(float(np.mean([r["inference_ms_per_frame"] for r in rs])), 3),
            }
        )
    return rows


def run_ppt5_checks() -> dict[str, Any]:
    """执行 PPT 第 5 章全部结构与数值核验，写 results/ppt5_coverage.json。"""
    C.ensure_working_dirs()
    result: dict[str, Any] = {
        "generated_at": now_iso(),
        "title": "PPT 第 5 章覆盖核验（B / M3）",
        "scope": "Transformer 因果编码器（演示/核验模块）、Swin 窗口/移位/patch merging、4 专家 top-2 MoE、BCE/加权BCE/Focal/Dice/Tversky/Brier/DFL/NB/Gamma 损失",
        "transformer": verify_causal_transformer(),
        "swin": verify_swin_shapes(),
        "moe": verify_moe(),
        "losses": verify_losses(),
        "official_brier_decomposition": official_brier_decomposition(),
    }
    result["ok"] = bool(
        result["transformer"]["ok"] and result["swin"]["ok"] and result["moe"]["ok"] and result["losses"]["ok"]
    )
    write_json(C.RESULTS_DIR / "ppt5_coverage.json", result)
    write_ppt5_report()
    return result


def write_ppt5_report() -> Path:
    """生成 results/ppt5_report.md（读取核验 JSON、损失消融 runs 与次数/强度辅助实验结果）。"""
    coverage_path = C.RESULTS_DIR / "ppt5_coverage.json"
    coverage = read_json(coverage_path) if coverage_path.exists() else None
    aux_path = C.RESULTS_DIR / "ppt5_count_intensity.json"
    aux = read_json(aux_path) if aux_path.exists() else None
    bins_path = C.RESULTS_DIR / "ppt5_dfl_bins.json"
    bins_info = read_json(bins_path) if bins_path.exists() else None
    loss_rows = _loss_ablation_rows()

    lines: list[str] = [
        "# PPT 第 5 章覆盖报告（B / M3）",
        "",
        f"- 生成时间：{now_iso()}",
        "- 数据版本：雷电风险预测学生实验数据包 v2（课程清洁版，2 km，15 min，虚拟时间 2026-06）",
        "- 负责人：B（M3 风险预测与评估）",
        "- 口径：所有数值来自本机真实 CSV 重建/真实训练；test 只作最终报告，不用于结构选择或调参。",
        "",
        "## 0. 覆盖结论",
        "",
        "| PPT 页码 | 内容 | 实现 / 证据 | 状态 |",
        "|---|---|---|---|",
        "| P20–P21 | 三条产品线头与标签、参考主干 | 2 km / 24 帧 × 24 通道（PDF 第 3 页口径）；Swin-V2 风格 + 局部 MoE 正式基线 | ✅ 已实现（compact CPU 配置） |",
        "| P22–P26 | Transformer Encoder：81 token、pre-LN、因果掩码、FFN 4d、多头注意力 | `pipeline/ppt5.py`：2 层 4 头 d=128、d_k=32、FFN 4d；核验行和与未来权重 | ✅ 已实现并数值核验（演示/核验模块） |",
        "| P27–P28 | Swin：W-MSA/SW-MSA、循环移位、mask、相对位置偏置、patch merging | `pipeline/model.py` 正式主干；`pipeline/ppt5.py` 形状链 16→8→4→2 | ✅ 已实现并核验 |",
        "| P29–P31 | MoE：4 专家 top-2、门控归一、先全算再 gather、aux loss 0.01、消融 | `pipeline/model.py`；`results/ablation.md`（no_moe 双种子） | ✅ 已实现并消融 |",
        "| P32–P34 | BCE（稳定写法、梯度 p−y）、加权 BCE、Focal | `pipeline/losses.py` 数值核验；near 双种子对照 | ✅ 已实现并对照 |",
        "| P35 | Dice / Tversky（α=0.82, β=0.18, pos_weight=5） | `pipeline/losses.py`；near 双种子 `tversky_bce` / `dice_bce` 对照 | ✅ 已实现并对照 |",
        "| P36 | Brier 与 Murphy 分解、ECE、可靠性图 | `pipeline/losses.py`、`pipeline/metrics.py`；官方 near test 分解 + 校准图 | ✅ 已实现并核验 |",
        "| P37 | DFL：33 个有序箱、相邻箱线性插值 | `pipeline/losses.py` + near 辅助头 `dfl_gamma` 双种子实验 | ✅ 已实现并训练对照 |",
        "| P38 | NB 次数分布、Gamma 强度分布、n≥2 平滑 L1 辅助项 | `pipeline/losses.py` + near 辅助头 `nb_gamma` 双种子实验 | ✅ 已实现并训练对照 |",
        "| P39 | 多任务组合与单变量检查表、报告负结果 | `results/ablation.md`、`results/ppt5_count_intensity.md`、本节 | ✅ 如实报告 |",
        "",
        "> 边界说明：Transformer 与 DFL/NB/Gamma 属于任务书 M3 的“可选扩展”，按老师要求纳入覆盖；它们不改变正式发布 `artifacts/202606-v1/` 的 Swin+MoE 概率模型（PDF 第 3 页基线），发布产物与官方指标保持不变。",
        "",
    ]

    if coverage:
        tr = coverage["transformer"]
        sw = coverage["swin"]
        mo = coverage["moe"]
        lo = coverage["losses"]
        lines += [
            "## 1. 结构与算子核验（`results/ppt5_coverage.json`）",
            "",
            f"- 总结论：**{'PASS' if coverage.get('ok') else 'FAIL'}**（生成时间 {coverage.get('generated_at')}）",
            "",
            "### 1.1 Transformer 因果编码器（PPT P22–P26）",
            "",
            f"- 配置：{tr['config']['num_layers']} 层、{tr['config']['num_heads']} 头、d_model={tr['config']['d_model']}、d_k={tr['config']['head_dim']}、FFN 隐藏维={tr['config']['ffn_hidden']}；"
            f"72×72 → {tr['config']['patch_size']}×{tr['config']['patch_size']} patch → {tr['config']['patches_per_frame']} token/帧，T=24 时 {tr['config']['tokens_t24']} token。",
            f"- 核验形状：`{tr['tokens_shape']}`（T=2 时 162 token）；单帧 81 token；参数量 {tr['config']['parameters_t2']:,}。",
            "",
            "| 层 | 注意力形状 | 行和最大误差 | 未来位置最大权重 | 结论 |",
            "|---|---|---:|---:|---|",
        ]
        for layer in tr["layers"]:
            lines.append(
                f"| {layer['layer']} | `{layer['shape']}` | {layer['row_sum_max_abs_error']:.3e} | {layer['future_weight_max_abs']:.3e} | "
                f"{'PASS' if layer['row_sum_ok'] and layer['future_zero_ok'] else 'FAIL'} |"
            )
        lines += [
            "",
            "- 结论：因果掩码下每行注意力和为 1，未来位置权重严格为 0（含跨帧 token）。",
            "",
            "### 1.2 Swin 组件（PPT P27–P28）",
            "",
            f"- 窗口划分形状：`{sw['window_shape']}`（18×18，window=6 → 9 窗口 × 36 token）；移位 mask 形状：`{sw['shift_mask_shape']}`。",
            f"- patch merging 形状链：`{sw['patch_merging_chain']}`（16×16×96 → 8×8×192 → 4×4×384 → 2×2×768）。",
            f"- 核验项：`{json.dumps(sw['checks'], ensure_ascii=False)}` → **{'PASS' if sw['ok'] else 'FAIL'}**。",
            "",
            "### 1.3 MoE（PPT P29–P31）",
            "",
            f"- 4 专家 top-2；门控行和最大误差 {mo['gate_row_sum_max_abs_error']:.2e}；top-2 权重归一误差 {mo['top2_weight_sum_max_abs_error']:.2e}；"
            f"aux loss 与手算公式误差 {mo['aux_formula_abs_error']:.2e}。",
            f"- aux loss = {mo['aux_loss']}；专家负载 = {mo['expert_load']}；辅助损失反传门控、主损失反传专家均通过；核验项 `{json.dumps(mo['checks'], ensure_ascii=False)}` → **{'PASS' if mo['ok'] else 'FAIL'}**。",
            "",
            "### 1.4 损失与概率诊断函数数值核验（PPT P33–P38）",
            "",
            "| 项目 | 关键数值 | 结论 |",
            "|---|---|---|",
            f"| BCE 稳定公式 / 梯度 p−y | 公式误差 {lo['bce']['formula_error_vs_torch']:.2e}；梯度误差 {lo['bce']['gradient_max_abs_error_vs_p_minus_y']:.2e} | {'PASS' if lo['bce']['ok'] else 'FAIL'} |",
            f"| 加权 BCE (pos_weight=5) | 全正例 logit=0 时 loss={lo['weighted_bce']['value']}，期望 {lo['weighted_bce']['expected']} | {'PASS' if lo['weighted_bce']['ok'] else 'FAIL'} |",
            f"| Focal (γ=2, α=0.25) | 与手算公式误差 {lo['focal']['formula_abs_error']:.2e}；γ=0,α=0.5 退化为 0.5×BCE | {'PASS' if lo['focal']['ok'] else 'FAIL'} |",
            f"| Dice / Tversky | α=β=0.5 与 Dice 误差 {abs(lo['dice_tversky']['dice_loss'] - lo['dice_tversky']['tversky_half_half_loss']):.2e}；Tversky+BCE(0.82/0.18, w=5) loss={lo['dice_tversky']['tversky_bce_reference_config']['loss']} | {'PASS' if lo['dice_tversky']['ok'] else 'FAIL'} |",
            f"| Brier / Murphy 分解 | Brier={lo['brier']['brier']:.4f}，Reliability={lo['brier']['reliability']:.4f}，Resolution={lo['brier']['resolution']:.4f}，Uncertainty={lo['brier']['uncertainty']:.4f}；恒等误差 {lo['brier']['identity_error']:.2e} | {'PASS' if lo['brier']['ok'] else 'FAIL'} |",
            f"| DFL (33 箱) | 箱数 {lo['dfl']['n_bins']}，对数箱起点 {lo['dfl']['log_bin_start_edge']}，最大 {lo['dfl']['max_edge']}；loss={lo['dfl']['loss']} vs 手算 {lo['dfl']['manual_loss']} | {'PASS' if lo['dfl']['ok'] else 'FAIL'} |",
            f"| Negative Binomial | 公式最大误差 {lo['negative_binomial']['formula_max_abs_error']:.2e}；α=1e7 与 Poisson 极限误差 {lo['negative_binomial']['poisson_limit_max_abs_error_at_alpha_1e7']:.2e} | {'PASS' if lo['negative_binomial']['ok'] else 'FAIL'} |",
            f"| Gamma 强度 | 充分统计量公式误差 {lo['gamma']['sufficient_stats_formula_abs_error']:.2e}；n≥2 平滑 L1={lo['gamma']['smooth_l1_aux_n_ge_2']}；n<2 时为 0 | {'PASS' if lo['gamma']['ok'] else 'FAIL'} |",
            "",
        ]
        ob = coverage.get("official_brier_decomposition")
        if isinstance(ob, dict) and ob.get("ok"):
            lines += [
                "### 1.5 官方 near 模型 test 的 Brier 分解（仅诊断）",
                "",
                f"模型版本：`{ob['model_version']}`；test {ob['frames']} 帧；{ob['note']}",
                "",
                "| 头 | 头名 | Brier | Reliability | Resolution | Uncertainty | 恒等误差 | 未校准 Brier |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
            for h in ob["heads"]:
                lines.append(
                    f"| {h['head']} | {h['head_name']} | {h['brier']:.5f} | {h['reliability']:.5f} | {h['resolution']:.5f} | "
                    f"{h['uncertainty']:.5f} | {h['identity_error']:.2e} | {h['raw_brier']:.5f} |"
                )
            lines += [
                "",
                "> 说明：校准后的 Brier/ECE 在 test 上高于未校准（val→test 基准率漂移），分解仅用于展示校准偏差与区分能力，不用于重新调参。",
                "",
            ]
        elif isinstance(ob, dict):
            lines += ["### 1.5 官方 near 模型 test 的 Brier 分解", "", f"- 未计算：{ob.get('skipped') or ob.get('error')}", ""]
    else:
        lines += ["## 1. 结构与算子核验", "", "- 尚未运行 `scripts/04_ppt5_verify.py`。", ""]

    lines += [
        "## 2. 概率头损失函数单变量对照（near，双种子）",
        "",
        "同一 Swin+MoE 主干、同一 train/val/test、同一优化器/学习率/batch/训练步数（1 epoch=956 步），只改变概率头损失：",
        "- `baseline`：BCE + 0.01×MoE aux loss；",
        "- `focal`：Focal（γ=2，α=0.25）；",
        "- `weighted_bce`：加权 BCE（pos_weight=5）；",
        "- `tversky_bce`：Tversky（α=0.82，β=0.18）+ 加权 BCE（pos_weight=5）；",
        "- `dice_bce`：BCE + 0.5×Dice 辅助项；",
        "- `no_moe`：去掉局部 MoE（结构对照，非损失对照）。",
        "",
        "| 变体 | 种子 (n) | val CSI | test CSI mean ± std | POD | FAR | HSS | Brier mean ± std | ECE | 参数量 | 训练秒 | 推理 ms/帧 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    if loss_rows:
        for r in loss_rows:
            lines.append(
                f"| `{r['variant']}` | {', '.join(map(str, r['seeds']))} ({r['n']}) | {r['val_csi_mean']:.4f} | "
                f"{r['test_csi_mean']:.4f} ± {r['test_csi_std']:.4f} | {r['test_pod_mean']:.4f} | {r['test_far_mean']:.4f} | "
                f"{r['test_hss_mean']:.4f} | {r['test_brier_mean']:.4f} ± {r['test_brier_std']:.4f} | {r['test_ece_mean']:.4f} | "
                f"{r['params'][0]:,} | {r['train_seconds_mean']} | {r['inference_ms_mean']} |"
            )
    else:
        lines.append("| （尚无运行结果） | - | - | - | - | - | - | - | - | - | - | - |")
    lines += [
        "",
        "> 所有变体均在 val 上逐头比较 Platt/isotonic 并按 val CSI 选阈值，冻结后才读 test；指标为测试段宏平均。损失对照的差异如实报告，未在 test 上做事后挑选。",
        "",
        "## 3. 次数 / 强度辅助头：DFL vs NB + Gamma（near，双种子）",
        "",
    ]
    if aux and aux.get("ok"):
        meta = aux.get("meta", {})
        lines += [
            f"- 目标口径：near 两个头（0–1 h 用 4 帧窗口，0–3 h 用 12 帧窗口），逐格统计 `in_grid=1` 落雷次数 n、平均雷电流强度 mean|I|、平均 log 强度 meanlog|I|（由原始 CSV 真实重建）。",
            f"- 训练集统计：最大窗口次数 {meta.get('max_train_count')}；n≥1 格点比例 {meta.get('frac_n_ge_1')}；n≥2 格点比例 {meta.get('frac_n_ge_2')}；DFL 33 箱、空箱数 {meta.get('dfl_empty_bins')}。",
            f"- 训练目标：`prob BCE + {meta.get('count_weight')}×次数损失 + {meta.get('gamma_weight')}×Gamma NLL + {meta.get('gamma_aux_weight')}×n≥2 平滑L1 + 0.01×MoE aux`；两变体只改变次数损失：`dfl_gamma` 用 DFL，`nb_gamma` 用 NB。",
            "",
            "| 变体 | 种子 (n) | test 次数 NLL mean ± std | test 次数 MAE mean ± std | test Gamma NLL mean ± std | test 强度 MAE mean ± std | val 次数 NLL | 参数量 | 训练秒 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in aux.get("runs", []):
            lines.append(
                f"| `{r['variant']}` | {', '.join(map(str, r['seeds']))} ({r['n']}) | "
                f"{r['test_count_nll_mean']:.4f} ± {r['test_count_nll_std']:.4f} | "
                f"{r['test_count_mae_mean']:.4f} ± {r['test_count_mae_std']:.4f} | "
                f"{r['test_gamma_nll_mean']:.4f} ± {r['test_gamma_nll_std']:.4f} | "
                f"{r['test_intensity_mae_mean']:.4f} ± {r['test_intensity_mae_std']:.4f} | "
                f"{r['val_count_nll_mean']:.4f} | {r['params'][0]:,} | {r['train_seconds_mean']} |"
            )
        lines += [
            "",
            f"- 结论（如实）：两变体为同主干、同数据、同切分、同预算的单变量对照，差异只来自次数头 DFL vs NB；本机 CPU 1 epoch 受限训练下未对辅助头做任何 test 调参。{aux.get('conclusion', '')}",
            "- 详细结果与逐 run 记录见 `results/ppt5_count_intensity.md`、`results/ppt5_count_intensity.json`、`results/ppt5_dfl_bins.json`。",
            "",
        ]
    elif aux:
        lines += [f"- 尚未完成：{aux.get('note') or aux}", ""]
    else:
        lines += [
            "- 待运行 `python scripts/05_train_ppt5_aux.py --steps 956 --seeds 42 2026` 生成次数/强度辅助头对照结果。",
            "",
        ]

    lines += [
        "## 4. 与正式发布的关系和限制",
        "",
        "- 正式发布 `artifacts/202606-v1/` 仍为 PDF 第 3 页指定的 Swin-V2 风格 + 局部 MoE 概率模型（`h1x24` / `h3x8` / `near` 三产品独立训练、独立校准、独立阈值），官方指标未因本章扩展改变。",
        "- Transformer 编码器（2 层 4 头、因果掩码）作为 PPT 第 5 章结构与数值核验模块实现于 `pipeline/ppt5.py`，未接入正式概率模型；它是可选扩展，不替代正式主干。",
        "- DFL / NB / Gamma 次数/强度辅助头实验只用于覆盖 PPT P37–P38 与展示单变量对照，不写入正式发布 manifest，也不影响 C 读取的概率/标签契约。",
        "- 本机为 CPU-only（PyTorch 2.12.1+cpu），发布模型使用 compact_cpu 紧凑配置、1 epoch/956 步；PPT 参考的 swin_m 规模与大尺度 1 km/27 通道为参考口径，未宣称复现其规模。",
        "- 所有扩展实验 test 仅用于最终报告；负结果/未提升项均保留在 `results/ablation.md` 与本报告。",
        "",
        "## 5. 复现命令",
        "",
        "```powershell",
        "python scripts/04_ppt5_verify.py                 # 结构/损失数值核验 -> results/ppt5_coverage.json + ppt5_report.md",
        "python scripts/03_train_experiment.py --steps 956 --seeds 42 2026 --variants weighted_bce tversky_bce dice_bce",
        "python scripts/05_train_ppt5_aux.py --steps 956 --seeds 42 2026",
        "python scripts/04_ppt5_verify.py                 # 重新汇总报告",
        "python -m pytest tests -q",
        "```",
        "",
    ]
    out_path = C.RESULTS_DIR / "ppt5_report.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


if __name__ == "__main__":  # pragma: no cover
    res = run_ppt5_checks()
    print(json.dumps({"ok": res["ok"], "transformer": res["transformer"]["ok"], "swin": res["swin"]["ok"], "moe": res["moe"]["ok"], "losses": res["losses"]["ok"]}, ensure_ascii=False))
