"""完整 swin_m 级 Swin-V2 + 局部 MoE 2 km 雷电风险模型。

与旧 ``pipeline/model.py`` 的 compact_cpu/standard_gpu 相比，本模块实现：

- 4 阶段层次（96 → 192 → 384 → 768 通道，depths = 2/2/18/2）；
- Swin-V2：残差后归一化、scaled cosine attention、log-spaced 连续相对位置偏置；
- W-MSA / SW-MSA、循环移位、attention mask、padding mask、Patch Merging；
- 3 个局部 MoE block（4 专家 top-2、aux loss E·Σf_iP_i，先算全部专家再 gather）；
- 3D 时空卷积 stem（24 帧 → 12 个时间步，展平后进入 2D Swin）；
- U 型解码器 + 同层跳过连接 + 末帧 / 多尺度窗口池化 shortcut；
- 可选次数/强度辅助头（DFL+Gamma 或 NB+Gamma），供 PPT 第 5 章对照实验使用。

旧 ``compact_cpu`` 权重和接口不受影响；三产品只是共享架构，分别初始化、训练和保存。
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from . import config as C


@dataclass(frozen=True)
class SwinMConfig:
    name: str = "swin_m"
    in_channels: int = 27
    time_steps: int = 24
    pad_to: int = 96
    stem_channels: int = 16
    stem_stride: int = 2
    embed_dim: int = 96
    depths: tuple[int, ...] = (2, 2, 18, 2)
    num_heads: tuple[int, ...] = (3, 6, 12, 24)
    windows: tuple[int, ...] = (8, 8, 6, 6)
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    drop_path: float = 0.1
    use_moe: bool = True
    num_experts: int = 4
    moe_top_k: int = 2
    moe_alpha: float = 0.01
    # 每个阶段使用 MoE 的 block 下标（0 起）；Stage 3 最后 2 个 + Stage 4 最后 1 个
    moe_blocks: tuple[tuple[int, ...], ...] = ((), (), (16, 17), (1,))
    decoder_dim: int = 128
    use_window_pool: bool = True
    grad_checkpoint: bool = False
    aux_task: str | None = None  # None | dfl_gamma | nb_gamma

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def swin_m_config(**overrides: Any) -> SwinMConfig:
    cfg = SwinMConfig(**overrides)
    for i, blocks in enumerate(cfg.moe_blocks):
        if i >= len(cfg.depths):
            raise ValueError("moe_blocks 阶段数超过 depths")
        if any(b < 0 or b >= cfg.depths[i] for b in blocks):
            raise ValueError(f"moe_blocks 下标越界: stage {i} depth {cfg.depths[i]}")
    return cfg


def config_from_dict(data: dict[str, Any]) -> SwinMConfig:
    """把 checkpoint / JSON 中的 dict 还原成带 tuple 字段的配置。"""
    data = dict(data)
    for key in ("depths", "num_heads", "windows"):
        if key in data and data[key] is not None:
            data[key] = tuple(int(x) for x in data[key])
    if "moe_blocks" in data and data["moe_blocks"] is not None:
        data["moe_blocks"] = tuple(tuple(int(x) for x in row) for row in data["moe_blocks"])
    if data.get("aux_task") == "None":
        data["aux_task"] = None
    allowed = set(SwinMConfig.__dataclass_fields__)
    return SwinMConfig(**{k: v for k, v in data.items() if k in allowed})


# ---------------------------------------------------------------------------
# 基础组件
# ---------------------------------------------------------------------------
class DropPath(nn.Module):
    def __init__(self, p: float = 0.0) -> None:
        super().__init__()
        self.p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.p <= 0.0 or not self.training:
            return x
        keep = 1.0 - self.p
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep)
        return x.div(keep) * mask


def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """[B,H,W,C] -> [B*nW, ws*ws, C]。"""
    B, H, W, Cdim = x.shape
    if H % window_size or W % window_size:
        raise ValueError(f"空间尺寸 {H}×{W} 不能被窗口 {window_size} 整除")
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, Cdim)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    return x.view(-1, window_size * window_size, Cdim)


def window_reverse(windows: torch.Tensor, window_size: int, H: int, W: int) -> torch.Tensor:
    B = int(windows.shape[0] / ((H // window_size) * (W // window_size)))
    Cdim = windows.shape[-1]
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, Cdim)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    return x.view(B, H, W, Cdim)


def mask_to_windows(mask: torch.Tensor, window_size: int) -> torch.Tensor:
    """[B,H,W] bool -> [B*nW, ws*ws] bool。"""
    B, H, W = mask.shape
    m = mask.view(B, H // window_size, window_size, W // window_size, window_size)
    return m.permute(0, 1, 3, 2, 4).contiguous().view(-1, window_size * window_size)


def downsample_valid(valid: torch.Tensor, kernel_size: int = 2) -> torch.Tensor:
    """有效格点 mask 2×2 下采样：目标块内至少有一个真实格点即为有效。"""
    return F.max_pool2d(valid.float().unsqueeze(1), kernel_size, kernel_size).squeeze(1) > 0


class LogCPB(nn.Module):
    """Swin-V2 log-spaced continuous relative position bias。"""

    def __init__(self, window_size: int, num_heads: int, hidden: int = 256) -> None:
        super().__init__()
        self.window_size = window_size
        self.num_heads = num_heads
        coords = torch.stack(
            torch.meshgrid(
                torch.arange(window_size, dtype=torch.float32),
                torch.arange(window_size, dtype=torch.float32),
                indexing="ij",
            )
        ).flatten(1)  # (2, N)
        rel = coords[:, :, None] - coords[:, None, :]  # (2, N, N)
        rel = torch.sign(rel) * torch.log1p(rel.abs())
        rel = rel.permute(1, 2, 0).reshape(-1, 2).contiguous()
        self.register_buffer("rel_coords", rel, persistent=False)
        self.mlp = nn.Sequential(
            nn.Linear(2, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, num_heads),
        )
        nn.init.trunc_normal_(self.mlp[0].weight, std=0.02)
        nn.init.zeros_(self.mlp[0].bias)
        nn.init.trunc_normal_(self.mlp[2].weight, std=0.02)
        nn.init.zeros_(self.mlp[2].bias)

    def forward(self) -> torch.Tensor:
        # (N*N, heads) -> (heads, N, N)
        out = self.mlp(self.rel_coords)
        N = self.window_size * self.window_size
        return out.view(N, N, self.num_heads).permute(2, 0, 1)


class WindowAttentionV2(nn.Module):
    """Scaled cosine attention + continuous relative position bias。"""

    def __init__(
        self,
        dim: int,
        window_size: int,
        num_heads: int,
        *,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("dim 必须能被 num_heads 整除")
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        # Swin-V2: 初始 logit scale = 10（对应 tau=0.1），限制 tau >= 0.01
        self.logit_scale = nn.Parameter(torch.log(torch.tensor(10.0)))
        self.cpb = LogCPB(window_size, num_heads)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        nW, N, Cdim = x.shape
        qkv = self.qkv(x).reshape(nW, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        scale = self.logit_scale.exp().clamp(min=1.0, max=100.0)
        attn = torch.matmul(q, k.transpose(-2, -1)) * scale
        attn = attn + self.cpb().unsqueeze(0)
        if mask is not None:
            attn = attn + mask.unsqueeze(1)
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).reshape(nW, N, Cdim)
        return self.dropout(self.proj(out))


class DenseFFN(nn.Module):
    def __init__(self, dim: int, hidden: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(self.act(self.fc1(x))))


class MoEFFN(nn.Module):
    """4 专家 top-2 局部 MoE；先算全部专家再 gather（与 PPT P29–P30 一致）。"""

    def __init__(
        self,
        dim: int,
        hidden: int,
        *,
        num_experts: int = 4,
        top_k: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if not (1 <= top_k <= num_experts):
            raise ValueError("top_k 必须在 1..num_experts 之间")
        self.dim = dim
        self.hidden = hidden
        self.num_experts = num_experts
        self.top_k = top_k
        self.gate = nn.Linear(dim, num_experts)
        self.experts = nn.ModuleList([DenseFFN(dim, hidden, dropout=dropout) for _ in range(num_experts)])
        self.last_load: torch.Tensor | None = None
        self.last_prob_mean: torch.Tensor | None = None
        self.last_entropy: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        tokens = x.reshape(-1, self.dim)
        n_tokens = tokens.shape[0]
        logits = self.gate(tokens)
        probs = F.softmax(logits, dim=-1)
        topv, topi = torch.topk(probs, k=self.top_k, dim=-1)
        topw = topv / topv.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        expert_outs = torch.stack([expert(tokens) for expert in self.experts], dim=1)
        gather_index = topi.unsqueeze(-1).expand(-1, -1, self.dim)
        selected = torch.gather(expert_outs, dim=1, index=gather_index)
        out = (selected * topw.unsqueeze(-1)).sum(dim=1)

        one_hot = F.one_hot(topi, num_classes=self.num_experts).to(probs.dtype)
        f = one_hot.sum(dim=1).mean(dim=0) / float(self.top_k)
        p_mean = probs.mean(dim=0)
        aux = float(self.num_experts) * torch.sum(f.detach() * p_mean)
        load = one_hot.sum(dim=(0, 1)) / max(1, n_tokens * self.top_k)
        with torch.no_grad():
            self.last_load = load.detach()
            self.last_prob_mean = p_mean.detach()
            entropy = -(probs * probs.clamp_min(1e-9).log()).sum(dim=-1).mean()
            self.last_entropy = entropy.detach()
        return out.reshape(orig_shape), aux


class SwinV2Block(nn.Module):
    def __init__(
        self,
        dim: int,
        *,
        num_heads: int,
        window_size: int,
        shift_size: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        drop_path: float = 0.0,
        use_moe: bool = False,
        num_experts: int = 4,
        top_k: int = 2,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.shift_size = shift_size
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttentionV2(dim, window_size, num_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.drop_path = DropPath(drop_path)
        hidden = int(dim * mlp_ratio)
        self.use_moe = use_moe
        self.ffn: nn.Module = (
            MoEFFN(dim, hidden, num_experts=num_experts, top_k=top_k, dropout=dropout)
            if use_moe
            else DenseFFN(dim, hidden, dropout=dropout)
        )
        self._mask_cache: dict[tuple[int, int, torch.device, torch.dtype], torch.Tensor] = {}

    def _shift_mask(self, H: int, W: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (H, W, device, dtype)
        if key in self._mask_cache:
            return self._mask_cache[key]
        ws, shift = self.window_size, self.shift_size
        img_mask = torch.zeros((1, H, W, 1), device=device, dtype=torch.float32)
        h_slices = (slice(0, -ws), slice(-ws, -shift), slice(-shift, None))
        w_slices = (slice(0, -ws), slice(-ws, -shift), slice(-shift, None))
        cnt = 0
        for h in h_slices:
            for w in w_slices:
                img_mask[:, h, w, :] = cnt
                cnt += 1
        mw = window_partition(img_mask, ws).squeeze(-1)  # [nW, N]
        attn_mask = mw.unsqueeze(1) - mw.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, -1e4).masked_fill(attn_mask == 0, 0.0)
        attn_mask = attn_mask.to(dtype=dtype)
        self._mask_cache[key] = attn_mask
        return attn_mask

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        # x: [B,H,W,C]；valid: [B,H,W] bool
        B, H, W, Cdim = x.shape
        ws, shift = self.window_size, self.shift_size
        shortcut = x
        x_in = x
        v_in = valid
        if shift > 0:
            x_in = torch.roll(x_in, shifts=(-shift, -shift), dims=(1, 2))
            v_in = torch.roll(v_in, shifts=(-shift, -shift), dims=(1, 2))
        windows = window_partition(x_in, ws)
        mask = None
        if shift > 0:
            m = self._shift_mask(H, W, x.device, windows.dtype)
            mask = m.repeat(B, 1, 1)
        v_win = mask_to_windows(v_in, ws)  # [B*nW, N]
        if not bool(v_win.all()):
            # 无效 key 对所有 query 屏蔽：先得到 [nW,N,N] 的可加 mask
            pad_key = (~v_win)[:, None, :].to(dtype=windows.dtype) * -1e4  # [nW,1,N]
            if mask is None:
                mask = pad_key.expand(-1, windows.shape[1], windows.shape[1])
            else:
                mask = mask + pad_key
        attn_windows = self.attn(windows, mask=mask)
        y = window_reverse(attn_windows, ws, H, W)
        if shift > 0:
            y = torch.roll(y, shifts=(shift, shift), dims=(1, 2))
        # Swin-V2 residual post-norm：子层输出先归一化，再加回主干
        x = shortcut + self.drop_path(self.norm1(y))

        if self.use_moe:
            ffn_out, aux = self.ffn(x)
            x = x + self.drop_path(self.norm2(ffn_out))
            return x, aux
        ffn_out = self.ffn(x)
        x = x + self.drop_path(self.norm2(ffn_out))
        return x, x.new_zeros(())


class PatchMerging(nn.Module):
    def __init__(self, dim: int, out_dim: int | None = None) -> None:
        super().__init__()
        self.out_dim = out_dim or dim * 2
        self.norm = nn.LayerNorm(4 * dim)
        self.reduction = nn.Linear(4 * dim, self.out_dim, bias=False)

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, H, W, Cdim = x.shape
        pad_h, pad_w = H % 2, W % 2
        vpad_h, vpad_w = pad_h, pad_w
        if pad_h or pad_w:
            x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
            valid = F.pad(valid, (0, pad_w, 0, pad_h))
        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        merged = torch.cat([x0, x1, x2, x3], dim=-1)
        out = self.reduction(self.norm(merged))
        # 新 token 有效当且仅当对应 2×2 块中至少一个有效格点
        new_valid = (
            valid[:, 0::2, 0::2] | valid[:, 1::2, 0::2] | valid[:, 0::2, 1::2] | valid[:, 1::2, 1::2]
        )
        return out, new_valid


class SwinStage(nn.Module):
    def __init__(
        self,
        dim: int,
        *,
        depth: int,
        num_heads: int,
        window_size: int,
        mlp_ratio: float,
        dropout: float,
        drop_path: float,
        use_moe: bool,
        moe_blocks: tuple[int, ...],
        num_experts: int,
        top_k: int,
        grad_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.grad_checkpoint = grad_checkpoint
        moe_set = set(moe_blocks)
        # 每个 block 的 DropPath 概率线性增加
        dpr = [drop_path * i / max(1, depth - 1) for i in range(depth)] if depth > 1 else [drop_path]
        self.blocks = nn.ModuleList(
            [
                SwinV2Block(
                    dim,
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=0 if i % 2 == 0 else window_size // 2,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    drop_path=dpr[i],
                    use_moe=use_moe and (i in moe_set),
                    num_experts=num_experts,
                    top_k=top_k,
                )
                for i in range(depth)
            ]
        )

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        aux_sum = x.new_zeros(())
        for blk in self.blocks:
            if self.grad_checkpoint and self.training:
                x, aux = checkpoint(blk, x, valid, use_reentrant=False)
            else:
                x, aux = blk(x, valid)
            if aux is not None:
                aux_sum = aux_sum + aux
        return x, aux_sum


# ---------------------------------------------------------------------------
# 解码器
# ---------------------------------------------------------------------------
class UpFuse(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.skip = nn.Conv2d(skip_ch, out_ch, kernel_size=1)
        self.fuse = nn.Sequential(
            nn.Conv2d(out_ch * 2, out_ch, kernel_size=3, padding=1),
            nn.GroupNorm(8, out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        y = self.up(x)
        s = self.skip(skip)
        if y.shape[-2:] != s.shape[-2:]:
            y = F.interpolate(y, size=s.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([y, s], dim=1))


class DecoderShortcut(nn.Module):
    """末帧（27 通道）+ 多尺度窗口池化 shortcut。"""

    def __init__(self, in_channels: int, out_dim: int, use_window_pool: bool = True) -> None:
        super().__init__()
        self.use_window_pool = use_window_pool
        self.last = nn.Sequential(nn.Conv2d(in_channels, 32, kernel_size=3, padding=1), nn.GELU())
        if use_window_pool:
            self.pool4 = nn.Sequential(nn.AvgPool2d(4, 4), nn.Conv2d(32, 32, 1), nn.GELU())
            self.pool8 = nn.Sequential(nn.AvgPool2d(8, 8), nn.Conv2d(32, 32, 1), nn.GELU())
        self.proj = nn.Sequential(nn.Conv2d(32, out_dim, 1), nn.GELU())

    def forward(self, last_frame: torch.Tensor) -> torch.Tensor:
        s = self.last(last_frame)
        if self.use_window_pool:
            p4 = F.interpolate(self.pool4(s), size=s.shape[-2:], mode="bilinear", align_corners=False)
            p8 = F.interpolate(self.pool8(s), size=s.shape[-2:], mode="bilinear", align_corners=False)
            s = s + p4 + p8
        return self.proj(s)


# ---------------------------------------------------------------------------
# 完整模型
# ---------------------------------------------------------------------------
class SwinMoE2kmFull(nn.Module):
    def __init__(self, cfg: SwinMConfig, num_outputs: int) -> None:
        super().__init__()
        self.config = cfg
        self.num_outputs = int(num_outputs)
        if cfg.time_steps % 2:
            raise ValueError("time_steps 必须为偶数（stem 时间下采样 stride=2）")
        if len(cfg.depths) != 4 or len(cfg.num_heads) != 4 or len(cfg.windows) != 4:
            raise ValueError("swin_m 需要 4 个阶段")
        if len(cfg.moe_blocks) != 4:
            raise ValueError("moe_blocks 需要 4 个阶段")
        self.pad_to = int(cfg.pad_to)
        if self.pad_to % 16:
            raise ValueError("pad_to 需要能被 16 整除（4 阶段层次 + stem stride 2）")
        self.stem_stride = int(cfg.stem_stride)
        self.base_res = self.pad_to // self.stem_stride  # 48
        res = [self.base_res // (2**i) for i in range(4)]
        for i, (h, ws) in enumerate(zip(res, cfg.windows)):
            if h % ws:
                raise ValueError(f"stage {i+1} 分辨率 {h} 不能被窗口 {ws} 整除")
        self.resolutions = res
        self.t_out = cfg.time_steps // 2

        # 3D 时空卷积 stem
        self.stem_conv = nn.Conv3d(
            cfg.in_channels,
            cfg.stem_channels,
            kernel_size=(2, 2, 2),
            stride=(2, 2, 2),
        )
        self.stem_proj = nn.Sequential(
            nn.Conv2d(cfg.stem_channels * self.t_out, cfg.embed_dim, kernel_size=1),
            nn.GELU(),
        )

        dims = [cfg.embed_dim * (2**i) for i in range(4)]
        self.stage_dims = dims
        stages = []
        for i in range(4):
            stages.append(
                SwinStage(
                    dims[i],
                    depth=cfg.depths[i],
                    num_heads=cfg.num_heads[i],
                    window_size=cfg.windows[i],
                    mlp_ratio=cfg.mlp_ratio,
                    dropout=cfg.dropout,
                    drop_path=cfg.drop_path,
                    use_moe=cfg.use_moe,
                    moe_blocks=cfg.moe_blocks[i],
                    num_experts=cfg.num_experts,
                    top_k=cfg.moe_top_k,
                    grad_checkpoint=cfg.grad_checkpoint,
                )
            )
        self.stage1, self.stage2, self.stage3, self.stage4 = stages
        self.down1 = PatchMerging(dims[0], dims[1])
        self.down2 = PatchMerging(dims[1], dims[2])
        self.down3 = PatchMerging(dims[2], dims[3])

        dec = int(cfg.decoder_dim)
        self.reduce4 = nn.Sequential(nn.Conv2d(dims[3], dec, 1), nn.GroupNorm(8, dec), nn.GELU())
        self.up3 = UpFuse(dec, dims[2], dec)
        self.up2 = UpFuse(dec, dims[1], dec)
        self.up1 = UpFuse(dec, dims[0], dec)
        self.final_up = nn.Sequential(
            nn.ConvTranspose2d(dec, 64, kernel_size=2, stride=2),
            nn.GELU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.shortcut = DecoderShortcut(cfg.in_channels, 64, cfg.use_window_pool)
        self.final_conv = nn.Sequential(nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.GELU())
        self.head = nn.Conv2d(64, self.num_outputs, kernel_size=1)

        self.aux_task = cfg.aux_task
        self.aux_per_head = 0
        self.aux_head: nn.Conv2d | None = None
        if self.aux_task == "dfl_gamma":
            self.aux_per_head = 33 + 2
        elif self.aux_task == "nb_gamma":
            self.aux_per_head = 2 + 2
        elif self.aux_task is not None:
            raise ValueError(f"未知 aux_task: {self.aux_task}")
        if self.aux_task is not None:
            self.aux_head = nn.Conv2d(64, self.num_outputs * self.aux_per_head, kernel_size=1)

        self.moe_layer_count = sum(
            1
            for stage in (self.stage1, self.stage2, self.stage3, self.stage4)
            for blk in stage.blocks
            if getattr(blk, "use_moe", False)
        )
        self.last_moe_stats: list[dict[str, Any]] = []

    def parameter_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    @property
    def config_dict(self) -> dict[str, Any]:
        return self.config.to_dict()

    def _forward_features(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int, torch.Tensor, torch.Tensor]:
        """返回 (融合后特征 [B,64,pad,pad], 真实 H, W, aux_loss, 有效 mask)。"""
        if x.dim() != 5:
            raise ValueError("输入必须为 [B, T, C, H, W]")
        B, T, Cdim, H, W = x.shape
        if T != self.config.time_steps or Cdim != self.config.in_channels:
            raise ValueError(f"输入时间/通道不匹配: 期望 T={self.config.time_steps}, C={self.config.in_channels}")
        pad_bottom = self.pad_to - H
        pad_right = self.pad_to - W
        if pad_bottom < 0 or pad_right < 0:
            raise ValueError("输入超过 pad_to，无法填充")
        x_pad = F.pad(x, (0, pad_right, 0, pad_bottom)) if (pad_bottom or pad_right) else x
        last_frame = x_pad[:, -1]
        valid = torch.zeros((B, self.pad_to, self.pad_to), dtype=torch.bool, device=x.device)
        valid[:, :H, :W] = True

        # Conv3D stem：时间 24 -> 12，空间 96 -> 48
        z = self.stem_conv(x_pad.permute(0, 2, 1, 3, 4))  # [B, Cs, Tz, Hz, Wz]
        Bz, Cz, Tz, Hz, Wz = z.shape
        z = z.permute(0, 3, 4, 2, 1).reshape(Bz, Hz, Wz, Tz * Cz)
        z = z.permute(0, 3, 1, 2)  # [B, Tz*Cs, Hz, Wz]
        z = self.stem_proj(z).permute(0, 2, 3, 1)  # [B, 48, 48, 96]
        valid = downsample_valid(valid, 2)  # [B, 48, 48]

        s1, aux1 = self.stage1(z, valid)
        d1, v1 = self.down1(s1, valid)
        s2, aux2 = self.stage2(d1, v1)
        d2, v2 = self.down2(s2, v1)
        s3, aux3 = self.stage3(d2, v2)
        d3, v3 = self.down3(s3, v2)
        s4, aux4 = self.stage4(d3, v3)

        aux = aux1 + aux2 + aux3 + aux4
        if self.moe_layer_count:
            aux = aux / float(self.moe_layer_count)

        # 解码：NHWC -> NCHW，逐级上采样并融合 skip
        f4 = s4.permute(0, 3, 1, 2)
        f = self.reduce4(f4)  # 6x6
        f = self.up3(f, s3.permute(0, 3, 1, 2))  # 12x12
        f = self.up2(f, s2.permute(0, 3, 1, 2))  # 24x24
        f = self.up1(f, s1.permute(0, 3, 1, 2))  # 48x48
        f = self.final_up(f)  # 96x96, 64
        short = self.shortcut(last_frame)
        f = self.final_conv(f + short)
        # 记录最后一次 MoE 路由状态（detach，不保留计算图）
        stats: list[dict[str, Any]] = []
        for si, stage in enumerate((self.stage1, self.stage2, self.stage3, self.stage4), start=1):
            for bi, blk in enumerate(stage.blocks):
                if getattr(blk, "use_moe", False):
                    ffn = blk.ffn
                    stats.append(
                        {
                            "stage": si,
                            "block": bi,
                            "load": ffn.last_load.detach().cpu().tolist() if ffn.last_load is not None else None,
                            "prob_mean": ffn.last_prob_mean.detach().cpu().tolist()
                            if ffn.last_prob_mean is not None
                            else None,
                            "entropy": float(ffn.last_entropy.detach().cpu())
                            if ffn.last_entropy is not None
                            else None,
                        }
                    )
        self.last_moe_stats = stats
        return f, H, W, aux, valid

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f, H, W, aux, _valid = self._forward_features(x)
        logits = self.head(f[:, :, :H, :W])
        return logits, aux

    def forward_with_aux(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.aux_head is None:
            raise RuntimeError("当前模型未启用 aux_task")
        f, H, W, aux, _valid = self._forward_features(x)
        f_crop = f[:, :, :H, :W]
        logits = self.head(f_crop)
        aux_out = self.aux_head(f_crop)
        B = aux_out.shape[0]
        aux_out = aux_out.reshape(B, self.num_outputs, self.aux_per_head, H, W)
        return logits, aux, aux_out

    def routing_summary(self) -> dict[str, Any]:
        if not self.last_moe_stats:
            return {"layers": [], "max_load": None, "load_cv": None, "mean_entropy": None}
        loads = [sum(item["load"]) / len(item["load"]) for item in self.last_moe_stats if item["load"]]
        max_load = max(max(item["load"]) for item in self.last_moe_stats if item["load"])
        import numpy as _np

        arr = _np.asarray([item["load"] for item in self.last_moe_stats if item["load"]], dtype=float)
        cv = float(arr.std(axis=1).mean() / max(1e-9, arr.mean()))
        ent = [item["entropy"] for item in self.last_moe_stats if item["entropy"] is not None]
        return {
            "layers": self.last_moe_stats,
            "max_load": max_load,
            "load_cv": cv,
            "mean_entropy": float(sum(ent) / len(ent)) if ent else None,
        }


def build_swin_m(product: str, cfg: SwinMConfig | None = None) -> SwinMoE2kmFull:
    if product not in C.PRODUCTS:
        raise ValueError(f"未知产品: {product}")
    cfg = cfg or swin_m_config()
    k = int(C.PRODUCTS[product]["head_count"])
    return SwinMoE2kmFull(cfg, k)


def swin_m_no_moe_config(**overrides: Any) -> SwinMConfig:
    base = swin_m_config(**overrides)
    return replace(base, name="swin_m_no_moe", use_moe=False, moe_blocks=((), (), (), ()))
