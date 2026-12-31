"""Swin-V2 风格 + 局部 MoE 的 2 km 网格雷电风险模型。

结构：
  输入 [B, 24帧, 24通道, 65, 71]
  → 填充至 72×72
  → 3D 卷积时空嵌入（4× 下采样，compact CPU 配置）
  → Swin 阶段 1（窗口注意力 + 移位窗口 + 局部 MoE）
  → Patch Merging
  → Swin 阶段 2（窗口注意力 + 移位窗口 + 局部 MoE）
  → 解码上采样（与阶段 1 跳连融合）→ 72×72，裁剪回 65×71
  → 与末帧快捷特征相加 → 1×1 卷积输出 K 个 logits

说明：
  - 这里实现的是 Swin-V2 风格（pre-LN、余弦注意力、对数间隔初始化不在本课程精简版中），
    保留 PDF 要求的窗口划分、循环移位与 mask、patch merging、4 专家 top-2 局部 MoE、
    负载均衡辅助损失与解码回 2 km 网格。
  - 所有配置写入模型卡；未使用任何外部预训练权重。
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config as C


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SwinMoEConfig:
    name: str = "compact_cpu"
    in_channels: int = C.FEATURE_CHANNELS
    time_steps: int = C.HISTORY_FRAMES
    pad_to: int = 72
    stem_stride: int = 4
    stem_channels: int = 16
    embed_dim: int = 48
    depths: tuple[int, int] = (2, 2)
    windows: tuple[int, int] = (6, 3)
    num_heads: tuple[int, int] = (4, 4)
    mlp_ratio: float = 2.0
    use_moe: bool = True
    num_experts: int = 4
    moe_top_k: int = 2
    moe_alpha: float = 0.01
    moe_blocks: tuple[tuple[int, ...], tuple[int, ...]] = ((1,), (1,))
    dropout: float = 0.0
    decoder_channels: int = 48
    use_cosine_attention: bool = True
    # PPT 第 5 章可选扩展：次数/强度辅助头（None 时模型结构与正式发布完全一致）
    aux_task: str | None = None  # None | dfl_gamma | nb_gamma

    def to_dict(self) -> dict:
        return asdict(self)


def compact_cpu_config() -> SwinMoEConfig:
    """CPU 可执行的紧凑配置（默认发布版本使用）。"""
    return SwinMoEConfig()


def standard_gpu_config() -> SwinMoEConfig:
    """较大配置，供有 CUDA 的环境使用；不改变对外输入输出契约。"""
    return SwinMoEConfig(
        name="standard_gpu",
        stem_stride=2,
        embed_dim=64,
        depths=(2, 2),
        windows=(6, 3),
        num_heads=(4, 8),
        mlp_ratio=4.0,
        decoder_channels=48,
    )


# ---------------------------------------------------------------------------
# 注意力与 MoE
# ---------------------------------------------------------------------------
class WindowAttention(nn.Module):
    """窗口多头自注意力；可选 Swin-V2 风格余弦缩放 + 相对位置偏置。"""

    def __init__(
        self,
        dim: int,
        window_size: int,
        num_heads: int,
        *,
        cosine: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("dim 必须能被 num_heads 整除")
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale_denom = math.sqrt(self.head_dim)
        self.cosine = cosine
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

        # 相对位置偏置表：(2M-1)^2 × heads
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) * (2 * window_size - 1), num_heads)
        )
        coords = torch.stack(
            torch.meshgrid(
                torch.arange(window_size, dtype=torch.long),
                torch.arange(window_size, dtype=torch.long),
                indexing="ij",
            )
        ).flatten(1)  # (2, N)
        rel = coords[:, :, None] - coords[:, None, :]  # (2, N, N)
        rel = rel.permute(1, 2, 0).contiguous()  # (N, N, 2)
        rel[:, :, 0] += window_size - 1
        rel[:, :, 1] += window_size - 1
        rel[:, :, 0] *= 2 * window_size - 1
        rel_index = rel.sum(-1)  # (N, N)
        self.register_buffer("relative_position_index", rel_index, persistent=False)
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

        # 余弦注意力温度；初始化为 1/sqrt(d_k)，等价于初始标准缩放点积
        self.logit_scale = nn.Parameter(torch.log(torch.tensor(1.0 / self.scale_denom)))
        self._mask_cache: dict[tuple[int, int, torch.device, torch.dtype], torch.Tensor] = {}

    def _shift_mask(self, H: int, W: int, shift: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (H, W, device, dtype)
        if key in self._mask_cache:
            return self._mask_cache[key]
        ws = self.window_size
        img_mask = torch.zeros((1, H, W, 1), device=device, dtype=torch.float32)
        h_slices = (slice(0, -ws), slice(-ws, -shift), slice(-shift, None))
        w_slices = (slice(0, -ws), slice(-ws, -shift), slice(-shift, None))
        cnt = 0
        for h in h_slices:
            for w in w_slices:
                img_mask[:, h, w, :] = cnt
                cnt += 1
        mask_windows = window_partition(img_mask, ws).view(-1, ws * ws)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, -100.0).masked_fill(attn_mask == 0, 0.0)
        attn_mask = attn_mask.to(dtype=dtype)
        self._mask_cache[key] = attn_mask
        return attn_mask

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """x: [nW, N, C]；mask: [nW, N, N]（移位窗口时传入）。"""
        nW, N, Cdim = x.shape
        qkv = self.qkv(x).reshape(nW, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if self.cosine:
            q = F.normalize(q, dim=-1)
            k = F.normalize(k, dim=-1)
            scale = self.logit_scale.exp().clamp(0.01, 100.0)
            attn = torch.matmul(q, k.transpose(-2, -1)) * scale
        else:
            attn = torch.matmul(q, k.transpose(-2, -1)) / self.scale_denom

        bias = self.relative_position_bias_table[self.relative_position_index.reshape(-1)]
        bias = bias.view(N, N, self.num_heads).permute(2, 0, 1)  # (heads, N, N)
        attn = attn + bias.unsqueeze(0)
        if mask is not None:
            # mask 按单样本 nW 生成；批大小 >1 时复制到每个样本
            if mask.shape[0] != nW:
                if nW % mask.shape[0] != 0:
                    raise RuntimeError(f"shift mask 窗口数 {mask.shape[0]} 与注意力窗口数 {nW} 不匹配")
                mask = mask.repeat(nW // mask.shape[0], 1, 1)
            # mask: [nW, N, N] -> 与 attn [nW, heads, N, N] 广播
            attn = attn + mask.unsqueeze(1)

        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v)  # (nW, heads, N, dh)
        out = out.transpose(1, 2).reshape(nW, N, Cdim)
        out = self.proj(out)
        return self.dropout(out)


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
    """4 专家 top-2 局部 MoE；先算全部专家再 gather，不宣称节省 FLOPs。"""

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
        self.last_expert_load: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: [..., C]；返回 (同形状输出, 原始 aux_loss = E * Σ f_i P_i)。"""
        orig_shape = x.shape
        tokens = x.reshape(-1, self.dim)
        n_tokens = tokens.shape[0]
        gate_logits = self.gate(tokens)
        probs = F.softmax(gate_logits, dim=-1)  # (N, E)
        topv, topi = torch.topk(probs, k=self.top_k, dim=-1)  # (N, k)
        topw = topv / topv.sum(dim=-1, keepdim=True).clamp_min(1e-9)  # 权重归一

        # 先算全部专家，再按 top-k 索引 gather
        expert_outs = torch.stack([expert(tokens) for expert in self.experts], dim=1)  # (N, E, C)
        gather_index = topi.unsqueeze(-1).expand(-1, -1, self.dim)
        selected = torch.gather(expert_outs, dim=1, index=gather_index)  # (N, k, C)
        out = (selected * topw.unsqueeze(-1)).sum(dim=1)

        # 负载均衡：f_i = 被选为 top-k 的 token 比例（含重复计次），P_i = 平均门控概率
        one_hot = F.one_hot(topi, num_classes=self.num_experts).to(probs.dtype)  # (N, k, E)
        f = one_hot.sum(dim=1).mean(dim=0) / float(self.top_k)  # (E,)
        p_mean = probs.mean(dim=0)  # (E,)
        aux_loss = float(self.num_experts) * torch.sum(f.detach() * p_mean)
        self.last_expert_load = (one_hot.sum(dim=(0, 1)) / max(1, n_tokens * self.top_k)).detach()
        return out.reshape(orig_shape), aux_loss


# ---------------------------------------------------------------------------
# 基础 Swin 组件
# ---------------------------------------------------------------------------
def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    B, H, W, Cdim = x.shape
    if H % window_size != 0 or W % window_size != 0:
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


class SwinBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        *,
        num_heads: int,
        window_size: int,
        shift_size: int,
        mlp_ratio: float = 2.0,
        dropout: float = 0.0,
        cosine: bool = True,
        use_moe: bool = False,
        num_experts: int = 4,
        top_k: int = 2,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.shift_size = shift_size
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, window_size, num_heads, cosine=cosine, dropout=dropout)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.use_moe = use_moe
        self.ffn: nn.Module = (
            MoEFFN(dim, hidden, num_experts=num_experts, top_k=top_k, dropout=dropout)
            if use_moe
            else DenseFFN(dim, hidden, dropout=dropout)
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, H, W, Cdim = x.shape
        shortcut = x
        y = self.norm1(x)
        if self.shift_size > 0:
            y = torch.roll(y, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
            mask = self.attn._shift_mask(H, W, self.shift_size, y.device, y.dtype)
        else:
            mask = None
        windows = window_partition(y, self.window_size)
        attn_windows = self.attn(windows, mask=mask)
        y = window_reverse(attn_windows, self.window_size, H, W)
        if self.shift_size > 0:
            y = torch.roll(y, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        x = shortcut + y

        normed = self.norm2(x)
        if self.use_moe:
            ffn_out, aux = self.ffn(normed)
        else:
            ffn_out, aux = self.ffn(normed), None
        x = x + ffn_out
        return x, aux


class PatchMerging(nn.Module):
    def __init__(self, dim: int, out_dim: int | None = None) -> None:
        super().__init__()
        self.out_dim = out_dim or dim * 2
        self.norm = nn.LayerNorm(4 * dim)
        self.reduction = nn.Linear(4 * dim, self.out_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W, Cdim = x.shape
        pad_h = H % 2
        pad_w = W % 2
        if pad_h or pad_w:
            x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        merged = torch.cat([x0, x1, x2, x3], dim=-1)
        return self.reduction(self.norm(merged))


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
        cosine: bool,
        use_moe: bool,
        moe_blocks: Sequence[int] = (),
        num_experts: int = 4,
        top_k: int = 2,
    ) -> None:
        super().__init__()
        self.window_size = window_size
        moe_set = set(int(i) for i in moe_blocks)
        blocks: list[SwinBlock] = []
        for i in range(depth):
            shift = 0 if i % 2 == 0 else window_size // 2
            blocks.append(
                SwinBlock(
                    dim,
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=shift,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    cosine=cosine,
                    use_moe=use_moe and (i in moe_set),
                    num_experts=num_experts,
                    top_k=top_k,
                )
            )
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        aux_sum = x.new_zeros(())
        for blk in self.blocks:
            x, aux = blk(x)
            if aux is not None:
                aux_sum = aux_sum + aux
        return x, aux_sum


# ---------------------------------------------------------------------------
# 2 km 网格模型
# ---------------------------------------------------------------------------
class SwinMoE2km(nn.Module):
    """面向 65×71 网格的两阶段 Swin + 局部 MoE 模型。"""

    def __init__(self, config: SwinMoEConfig, num_outputs: int) -> None:
        super().__init__()
        self.config = config
        self.num_outputs = int(num_outputs)
        if config.time_steps % config.stem_stride != 0:
            raise ValueError("time_steps 必须能被 stem_stride 整除")
        if config.pad_to % config.stem_stride != 0:
            raise ValueError("pad_to 必须能被 stem_stride 整除")
        s0 = config.pad_to // config.stem_stride
        s1 = s0 // 2
        if s0 % config.windows[0] != 0:
            raise ValueError(f"阶段 1 空间尺寸 {s0} 不能被窗口 {config.windows[0]} 整除")
        if s1 % config.windows[1] != 0:
            raise ValueError(f"阶段 2 空间尺寸 {s1} 不能被窗口 {config.windows[1]} 整除")
        # 阶段 1 分辨率 s0，patch merging 后为 s1；解码先回到 s0，再经 log2(stem_stride) 次 ×2 回到 pad_to。
        self.s0 = s0
        self.s1 = s1

        self.stem_conv = nn.Conv3d(
            config.in_channels,
            config.stem_channels,
            kernel_size=config.stem_stride,
            stride=config.stem_stride,
        )
        t_out = config.time_steps // config.stem_stride
        self.stem_proj = nn.Sequential(
            nn.Conv2d(config.stem_channels * t_out, config.embed_dim, kernel_size=1),
            nn.GELU(),
        )
        self.stage1 = SwinStage(
            config.embed_dim,
            depth=config.depths[0],
            num_heads=config.num_heads[0],
            window_size=config.windows[0],
            mlp_ratio=config.mlp_ratio,
            dropout=config.dropout,
            cosine=config.use_cosine_attention,
            use_moe=config.use_moe,
            moe_blocks=config.moe_blocks[0],
            num_experts=config.num_experts,
            top_k=config.moe_top_k,
        )
        self.down1 = PatchMerging(config.embed_dim, config.embed_dim * 2)
        self.stage2 = SwinStage(
            config.embed_dim * 2,
            depth=config.depths[1],
            num_heads=config.num_heads[1],
            window_size=config.windows[1],
            mlp_ratio=config.mlp_ratio,
            dropout=config.dropout,
            cosine=config.use_cosine_attention,
            use_moe=config.use_moe,
            moe_blocks=config.moe_blocks[1],
            num_experts=config.num_experts,
            top_k=config.moe_top_k,
        )

        dec_ch = config.decoder_channels
        self.up1 = nn.ConvTranspose2d(config.embed_dim * 2, dec_ch, kernel_size=2, stride=2)
        self.fuse = nn.Sequential(
            nn.Conv2d(dec_ch + config.embed_dim, dec_ch, kernel_size=1),
            nn.GELU(),
        )
        # 从阶段 1 分辨率上采样回 pad_to；额外上采样次数 = log2(stem_stride)
        n_extra = int(round(math.log2(config.stem_stride)))
        extras: list[nn.Module] = []
        cur = dec_ch
        for i in range(n_extra):
            out_ch = 24 if i == n_extra - 1 else 32
            extras.append(
                nn.Sequential(
                    nn.ConvTranspose2d(cur, out_ch, kernel_size=2, stride=2),
                    nn.GELU(),
                    nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
                    nn.GELU(),
                )
            )
            cur = out_ch
        self.up_extra = nn.ModuleList(extras)
        self.shortcut_proj = nn.Conv2d(6, cur, kernel_size=1)
        self.norm_out = nn.LayerNorm(cur)
        self.head = nn.Conv2d(cur, self.num_outputs, kernel_size=1)
        # PPT 第 5 章可选扩展：次数/强度辅助头（每个产品头输出 per_head 个通道）
        self.aux_task = getattr(config, "aux_task", None)
        self.aux_per_head = 0
        self.aux_head: nn.Conv2d | None = None
        if self.aux_task == "dfl_gamma":
            self.aux_per_head = 33 + 2  # 33 个 DFL 箱 logits + Gamma (mu_I, k)
        elif self.aux_task == "nb_gamma":
            self.aux_per_head = 2 + 2  # NB (mu, alpha) + Gamma (mu_I, k)
        elif self.aux_task is not None:
            raise ValueError(f"未知 aux_task: {self.aux_task}")
        if self.aux_task is not None:
            self.aux_head = nn.Conv2d(cur, self.num_outputs * self.aux_per_head, kernel_size=1)
        self.moe_layer_count = sum(
            1
            for stage in (self.stage1, self.stage2)
            for blk in stage.blocks
            if getattr(blk, "use_moe", False)
        )

    def parameter_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def _forward_backbone(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int, torch.Tensor]:
        """共享主干：返回 (末层特征 [B,C,pad,pad], H, W, MoE aux_loss)。"""
        if x.dim() != 5:
            raise ValueError("输入必须为 [B, T, C, H, W]")
        B, T, Cdim, H, W = x.shape
        if T != self.config.time_steps or Cdim != self.config.in_channels:
            raise ValueError(f"输入时间/通道不匹配: 期望 T={self.config.time_steps}, C={self.config.in_channels}")
        pad_bottom = self.config.pad_to - H
        pad_right = self.config.pad_to - W
        if pad_bottom < 0 or pad_right < 0:
            raise ValueError("输入超过 pad_to，无法填充")
        if pad_bottom or pad_right:
            x_pad = F.pad(x, (0, pad_right, 0, pad_bottom))
        else:
            x_pad = x
        # shortcut 使用末帧 6 个通道（5 个动态 + 第一个静态）
        shortcut = x_pad[:, -1, :6, :, :]

        # [B,T,C,H,W] -> [B,C,T,H,W] -> Conv3d -> [B,C',T',H',W']
        z = self.stem_conv(x_pad.permute(0, 2, 1, 3, 4))
        Bz, Cz, Tz, Hz, Wz = z.shape
        z = z.permute(0, 2, 1, 3, 4).reshape(Bz, Tz * Cz, Hz, Wz)
        z = self.stem_proj(z)  # [B, C0, s0, s0]
        z = z.permute(0, 2, 3, 1)  # [B, H, W, C]

        s1, aux1 = self.stage1(z)
        down = self.down1(s1)
        s2, aux2 = self.stage2(down)

        y = s2.permute(0, 3, 1, 2)  # [B, 2C, s1, s1]
        y = self.up1(y)  # [B, dec, s0, s0]
        f = torch.cat([y, s1.permute(0, 3, 1, 2)], dim=1)
        f = self.fuse(f)
        for extra in self.up_extra:
            f = extra(f)  # 最终 [B, 24, pad_to, pad_to]
        f = f + self.shortcut_proj(shortcut)
        f = f.permute(0, 2, 3, 1)
        f = self.norm_out(f)
        f = f.permute(0, 3, 1, 2)
        aux = (aux1 + aux2) / max(1, self.moe_layer_count) if self.moe_layer_count else f.new_zeros(())
        return f, H, W, aux

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: [B, T, C, H, W]；返回 (logits [B,K,65,71], aux_loss)。"""
        f, H, W, aux = self._forward_backbone(x)
        logits = self.head(f[:, :, :H, :W])  # 裁剪回 65×71
        return logits, aux

    def forward_with_aux(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """PPT 第 5 章可选扩展：同时输出概率头 logits 与次数/强度辅助头。

        返回 (logits [B,K,H,W], aux_loss, aux_out [B,K,aux_per_head,H,W])。
        `dfl_gamma`: aux_per_head=35（33 DFL + 2 Gamma）；`nb_gamma`: aux_per_head=4（2 NB + 2 Gamma）。
        """
        if self.aux_head is None:
            raise RuntimeError("当前模型配置未启用 aux_task，无法调用 forward_with_aux")
        f, H, W, aux = self._forward_backbone(x)
        f_crop = f[:, :, :H, :W]
        logits = self.head(f_crop)
        aux_out = self.aux_head(f_crop)
        B, _, hh, ww = aux_out.shape
        aux_out = aux_out.reshape(B, self.num_outputs, self.aux_per_head, hh, ww)
        return logits, aux, aux_out


def build_model(product: str, config: SwinMoEConfig) -> SwinMoE2km:
    if product not in C.PRODUCTS:
        raise ValueError(f"未知产品: {product}")
    k = int(C.PRODUCTS[product]["head_count"])
    return SwinMoE2km(config, k)
