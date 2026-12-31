"""PPT 第 5 章损失函数与概率诊断工具。

覆盖：
  - BCE（logit 稳定写法）与加权 BCE（pos_weight）
  - Focal Loss（alpha / gamma）
  - Dice / Tversky（soft TP/FP/FN，Tversky+BCE 参考配置 alpha=0.82, beta=0.18, pos_weight=5）
  - Brier score 与 Murphy 分解（Reliability - Resolution + Uncertainty）
  - DFL（33 个有序箱：0 单独；1..10 各一箱；10.5..400 共 22 个对数间隔箱）
  - Negative Binomial（mu, alpha）次数 NLL
  - Gamma（mu_I, k）强度 NLL 与 n>=2 平滑 L1 辅助项

所有实现只做数值计算，不读取 test 或任何真实数据文件，便于单元测试。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# 二分类概率头损失
# ---------------------------------------------------------------------------


def bce_with_logits_stable(
    logits: torch.Tensor, targets: torch.Tensor, reduction: str = "mean"
) -> torch.Tensor:
    """logit 稳定 BCE：max(z,0) - z*y + log(1 + exp(-|z|))。"""
    z = logits
    y = targets
    loss = torch.clamp(z, min=0) - z * y + torch.log1p(torch.exp(-torch.abs(z)))
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    if reduction == "none":
        return loss
    raise ValueError(f"未知 reduction: {reduction}")


def weighted_bce_with_logits(
    logits: torch.Tensor, targets: torch.Tensor, pos_weight: float = 5.0
) -> torch.Tensor:
    pw = torch.as_tensor(float(pos_weight), dtype=logits.dtype, device=logits.device)
    return F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pw)


def focal_bce_with_logits(
    logits: torch.Tensor, targets: torch.Tensor, gamma: float = 2.0, alpha: float = 0.25
) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    pt = torch.exp(-bce)
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    loss = alpha_t * (1.0 - pt).pow(gamma) * bce
    return loss.mean()


def _soft_counts(logits: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    p = torch.sigmoid(logits)
    y = targets
    tp = (p * y).sum()
    fp = (p * (1.0 - y)).sum()
    fn = ((1.0 - p) * y).sum()
    return tp, fp, fn


def dice_loss_with_logits(
    logits: torch.Tensor, targets: torch.Tensor, eps: float = 1.0
) -> torch.Tensor:
    """soft Dice 损失：1 - (2TP + 2·eps) / (2TP + FP + FN + 2·eps)。

    采用与 Tversky 相同的平滑约定（Tversky 分母的 eps 加倍后即 Dice），
    因此 Tversky 在 alpha=beta=0.5 时与 Dice 严格等价（PPT 第 35 页）。
    """
    tp, fp, fn = _soft_counts(logits, targets)
    dice = (2.0 * tp + 2.0 * eps) / (2.0 * tp + fp + fn + 2.0 * eps)
    return 1.0 - dice


def tversky_loss_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.82,
    beta: float = 0.18,
    eps: float = 1.0,
) -> torch.Tensor:
    """soft Tversky 损失：1 - (TP + eps) / (TP + alpha*FN + beta*FP + eps)。"""
    tp, fp, fn = _soft_counts(logits, targets)
    tversky = (tp + eps) / (tp + alpha * fn + beta * fp + eps)
    return 1.0 - tversky


def tversky_bce_loss_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    alpha: float = 0.82,
    beta: float = 0.18,
    pos_weight: float = 5.0,
    tversky_weight: float = 1.0,
) -> torch.Tensor:
    """PPT 第 35 页参考配置：加权 BCE + Tversky 辅助项。"""
    return weighted_bce_with_logits(logits, targets, pos_weight=pos_weight) + tversky_weight * tversky_loss_with_logits(
        logits, targets, alpha=alpha, beta=beta
    )


def dice_bce_loss_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    dice_weight: float = 0.5,
    pos_weight: float | None = None,
) -> torch.Tensor:
    """BCE + Dice 辅助项；pos_weight 为空时使用普通 BCE。"""
    if pos_weight is None:
        bce = F.binary_cross_entropy_with_logits(logits, targets)
    else:
        bce = weighted_bce_with_logits(logits, targets, pos_weight=pos_weight)
    return bce + dice_weight * dice_loss_with_logits(logits, targets)


# ---------------------------------------------------------------------------
# Brier 与分解
# ---------------------------------------------------------------------------


def brier_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.asarray(probs, dtype=np.float64).ravel()
    return float(np.mean((p - y) ** 2)) if y.size else 0.0


def brier_decomposition(y_true: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    """Murphy 分解：Brier = Reliability - Resolution + Uncertainty。

    按唯一预测概率分组（等价于以预测值本身为分箱），分解恒等式严格成立。
    """
    y = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.asarray(probs, dtype=np.float64).ravel()
    n = int(y.size)
    if n == 0:
        return {
            "brier": 0.0,
            "reliability": 0.0,
            "resolution": 0.0,
            "uncertainty": 0.0,
            "identity_error": 0.0,
            "n_groups": 0,
            "base_rate": 0.0,
        }
    order = np.argsort(p, kind="mergesort")
    ps = p[order]
    ys = y[order]
    uniq, starts = np.unique(ps, return_index=True)
    counts = np.diff(np.append(starts, n)).astype(np.float64)
    sums = np.add.reduceat(ys, starts)
    obs_freq = sums / counts  # o_k
    base = float(ys.mean())
    reliability = float(np.sum(counts * (uniq - obs_freq) ** 2) / n)
    resolution = float(np.sum(counts * (obs_freq - base) ** 2) / n)
    uncertainty = float(base * (1.0 - base))
    brier = float(np.mean((p - y) ** 2))
    identity_error = abs(brier - (reliability - resolution + uncertainty))
    return {
        "brier": round(brier, 8),
        "reliability": round(reliability, 8),
        "resolution": round(resolution, 8),
        "uncertainty": round(uncertainty, 8),
        "identity_error": float(identity_error),
        "n_groups": int(uniq.size),
        "base_rate": round(base, 8),
    }


# ---------------------------------------------------------------------------
# DFL：33 个有序箱
# ---------------------------------------------------------------------------


def make_dfl_edges(
    max_value: float = 400.0, int_max: int = 10, n_log_bins: int = 22
) -> np.ndarray:
    """返回 34 个箱边界（33 箱）：

    bin 0: [0, 0.5)（0 计数值单独一箱）
    bin 1..10: [k-0.5, k+0.5)（1..10 各一箱）
    bin 11..32: [10.5, 400] 的 22 个对数间隔箱
    """
    base = [0.0] + [float(k) - 0.5 for k in range(1, int_max + 1)] + [float(int_max) + 0.5]
    log_edges = np.geomspace(float(int_max) + 0.5, float(max_value), n_log_bins + 1)
    edges = np.concatenate([np.asarray(base, dtype=np.float64), log_edges[1:]])
    if len(edges) - 1 != 33:
        raise AssertionError(f"DFL 应有 33 箱，实际 {len(edges) - 1}")
    return edges


def default_dfl_centers(edges: np.ndarray, int_max: int = 10) -> np.ndarray:
    """无训练统计时的箱代表值：0、1..10、对数箱取几何中点。"""
    n_bins = len(edges) - 1
    centers = np.zeros(n_bins, dtype=np.float64)
    centers[0] = 0.0
    centers[1 : int_max + 1] = np.arange(1, int_max + 1, dtype=np.float64)
    log_edges = edges[int_max + 1 :]
    centers[int_max + 1 :] = np.sqrt(log_edges[:-1] * log_edges[1:])
    return centers


def compute_dfl_centers(
    train_counts: np.ndarray,
    edges: np.ndarray | None = None,
    *,
    int_max: int = 10,
) -> dict[str, Any]:
    """按训练集落雷次数的条件均值计算每箱 c_k；空箱回退到默认中心。"""
    edges = make_dfl_edges() if edges is None else np.asarray(edges, dtype=np.float64)
    n_bins = len(edges) - 1
    values = np.clip(np.asarray(train_counts, dtype=np.float64).ravel(), 0.0, float(edges[-1]))
    idx = np.clip(np.searchsorted(edges, values, side="right") - 1, 0, n_bins - 1)
    bin_counts = np.bincount(idx, minlength=n_bins).astype(np.float64)
    bin_sums = np.bincount(idx, weights=values, minlength=n_bins).astype(np.float64)
    fallback = default_dfl_centers(edges, int_max=int_max)
    centers = np.where(bin_counts > 0, bin_sums / np.maximum(bin_counts, 1.0), fallback)
    centers[0] = 0.0 if bin_counts[0] > 0 else 0.0
    return {
        "edges": edges,
        "centers": centers,
        "fallback_centers": fallback,
        "bin_train_counts": bin_counts.astype(np.int64),
        "empty_bins": int((bin_counts == 0).sum()),
        "max_train_value": float(values.max()) if values.size else 0.0,
        "clipped_fraction": float((np.asarray(train_counts).ravel() > float(edges[-1])).mean())
        if np.asarray(train_counts).size
        else 0.0,
    }


def dfl_loss_from_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    edges: np.ndarray | torch.Tensor,
) -> torch.Tensor:
    """DFL 损失：logits [..., 33]，targets [...]（连续值，落雷次数）。

    目标 y 落在第 i 箱时 f = (y - e_i)/(e_{i+1}-e_i)，
    L = -(1-f) log p_i - f log p_{i+1}；y=0 只使用第 0 箱（f=0）。
    最后一箱按相邻 31/32 箱线性插值并截断 f=1。
    """
    n_bins = logits.shape[-1]
    if n_bins != int(len(edges) - 1):
        raise ValueError(f"logits 最后一维 {n_bins} 与 edges 箱数 {len(edges) - 1} 不符")
    edges_t = torch.as_tensor(np.asarray(edges, dtype=np.float64), dtype=logits.dtype, device=logits.device)
    flat_logits = logits.reshape(-1, n_bins)
    flat_targets = targets.reshape(-1).to(dtype=logits.dtype, device=logits.device)
    t = torch.clamp(flat_targets, min=edges_t[0], max=edges_t[-1])
    idx = torch.searchsorted(edges_t, t, right=True) - 1
    idx = torch.clamp(idx, 0, n_bins - 2)
    e_lo = edges_t[idx]
    e_hi = edges_t[idx + 1]
    f = torch.clamp((t - e_lo) / (e_hi - e_lo).clamp_min(1e-12), 0.0, 1.0)
    log_probs = F.log_softmax(flat_logits, dim=-1)
    lp_i = log_probs.gather(1, idx.unsqueeze(1)).squeeze(1)
    lp_next = log_probs.gather(1, (idx + 1).unsqueeze(1)).squeeze(1)
    loss = -(1.0 - f) * lp_i - f * lp_next
    return loss.mean()


def dfl_expected_count(
    logits: torch.Tensor, centers: np.ndarray | torch.Tensor
) -> torch.Tensor:
    """对 33 箱 softmax 概率按箱条件均值 c_k 求期望落雷次数。"""
    c = torch.as_tensor(np.asarray(centers, dtype=np.float64), dtype=logits.dtype, device=logits.device)
    probs = F.softmax(logits, dim=-1)
    return (probs * c).sum(dim=-1)


# ---------------------------------------------------------------------------
# Negative Binomial 次数分布
# ---------------------------------------------------------------------------


def nb_nll_with_params(
    counts: torch.Tensor, mu: torch.Tensor, alpha: torch.Tensor
) -> torch.Tensor:
    """NB NLL（逐元素）：P(N=n)=Γ(n+α)/(Γ(α)n!) (α/(α+μ))^α (μ/(α+μ))^n。"""
    c = counts.to(dtype=mu.dtype)
    mu_safe = torch.clamp(mu, min=1e-6)
    alpha_safe = torch.clamp(alpha, min=1e-6)
    log_denom = torch.log(alpha_safe + mu_safe)
    log_ratio = torch.log(alpha_safe) - log_denom
    nll = (
        torch.lgamma(alpha_safe)
        + torch.lgamma(c + 1.0)
        - torch.lgamma(c + alpha_safe)
        - alpha_safe * log_ratio
        - c * (torch.log(mu_safe) - log_denom)
    )
    return nll


def nb_nll_from_logits(
    counts: torch.Tensor,
    mu_logits: torch.Tensor,
    alpha_logits: torch.Tensor,
) -> torch.Tensor:
    mu = F.softplus(mu_logits) + 1e-6
    alpha = F.softplus(alpha_logits) + 1e-4
    return nb_nll_with_params(counts, mu, alpha).mean()


def nb_mean_variance(mu: torch.Tensor, alpha: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """E[N]=mu，Var(N)=mu + mu^2/alpha。"""
    return mu, mu + mu * mu / torch.clamp(alpha, min=1e-9)


# ---------------------------------------------------------------------------
# Gamma 雷电流强度分布
# ---------------------------------------------------------------------------


def gamma_nll_sufficient(
    count: torch.Tensor,
    mean_i: torch.Tensor,
    mean_log_i: torch.Tensor,
    mu_i: torch.Tensor,
    k: torch.Tensor,
) -> torch.Tensor:
    """由每格充分统计量 (n, meanI, meanlog) 计算 Gamma 总 NLL（n=0 的格返回 0）。

    Gamma(k, θ=μ_I/k) 的每格 n 个事件 NLL：
      -[(k-1)·ΣlogI - ΣI/θ - n·k·logθ - n·logΓ(k)]
    """
    n = count.to(dtype=mu_i.dtype)
    mu_safe = torch.clamp(mu_i, min=1e-4)
    k_safe = torch.clamp(k, min=1e-4)
    theta = mu_safe / k_safe
    mi = torch.clamp(mean_i.to(dtype=mu_i.dtype), min=1e-6)
    ml = mean_log_i.to(dtype=mu_i.dtype)
    nll = -(
        (k_safe - 1.0) * n * ml
        - n * mi / theta
        - n * k_safe * torch.log(theta)
        - n * torch.lgamma(k_safe)
    )
    return torch.where(count > 0, nll, torch.zeros_like(nll))


def gamma_nll_from_logits(
    counts: torch.Tensor,
    mean_i: torch.Tensor,
    mean_log_i: torch.Tensor,
    mu_logits: torch.Tensor,
    k_logits: torch.Tensor,
) -> torch.Tensor:
    """按 n>0 格点求平均的 Gamma NLL（用于训练/评估）。"""
    mu = F.softplus(mu_logits) + 1e-4
    k = F.softplus(k_logits) + 1e-4
    per_cell = gamma_nll_sufficient(counts, mean_i, mean_log_i, mu, k)
    denom = (counts > 0).sum().clamp_min(1).to(dtype=per_cell.dtype)
    return per_cell.sum() / denom


def gamma_intensity_smooth_l1(
    counts: torch.Tensor,
    mean_i: torch.Tensor,
    mu_logits: torch.Tensor,
    *,
    weight: float = 0.1,
    beta: float = 1.0,
) -> torch.Tensor:
    """PPT 第 38 页：n>=2 的格点加平滑 L1 辅助项（log1p 强度域，避免强电流尺度主导）。"""
    mask = counts >= 2
    if not bool(mask.any()):
        return torch.zeros((), dtype=mu_logits.dtype, device=mu_logits.device)
    pred = torch.log1p(F.softplus(mu_logits[mask]) + 1e-4)
    target = torch.log1p(torch.clamp(mean_i[mask], min=0.0))
    return float(weight) * F.smooth_l1_loss(pred, target, beta=beta)
