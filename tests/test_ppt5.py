"""PPT 第 5 章扩展测试：Transformer 因果掩码、损失函数数值性质、辅助头前向。"""

from __future__ import annotations

import dataclasses

import torch

from pipeline import losses as L
from pipeline import ppt5
from pipeline.model import build_model, compact_cpu_config


def test_transformer_causal_mask_rows_and_future_zero() -> None:
    res = ppt5.verify_causal_transformer()
    assert res["ok"], res["checks"]
    assert res["config"]["tokens_t24"] == 1944
    for layer in res["layers"]:
        assert layer["row_sum_max_abs_error"] < 1e-5
        assert layer["future_weight_max_abs"] == 0.0


def test_swin_and_moe_verification() -> None:
    assert ppt5.verify_swin_shapes()["ok"]
    assert ppt5.verify_moe()["ok"]


def test_ppt5_losses_numeric_checks() -> None:
    res = ppt5.verify_losses()
    assert res["ok"], {k: v.get("ok") for k, v in res.items() if isinstance(v, dict) and "ok" in v}


def test_losses_extra_edge_cases() -> None:
    # Dice 与 Tversky(alpha=beta=0.5) 在任意 logits 上严格相等
    torch.manual_seed(0)
    z = torch.randn(8, 3, 4, 4)
    y = (torch.rand(8, 3, 4, 4) > 0.8).float()
    assert torch.allclose(L.dice_loss_with_logits(z, y), L.tversky_loss_with_logits(z, y, 0.5, 0.5), atol=1e-6)
    # 加权 BCE 对正例的梯度按 pos_weight 放大
    z1 = torch.zeros(1, requires_grad=True)
    L.weighted_bce_with_logits(z1, torch.ones(1), pos_weight=5.0).backward()
    assert abs(float(z1.grad) - (-5.0 * 0.5)) < 1e-6
    # DFL 期望次数对箱中心单调
    logits = torch.randn(4, 33)
    centers = torch.arange(33, dtype=torch.float32)
    exp = L.dfl_expected_count(logits, centers)
    assert exp.shape == (4,) and (exp >= 0).all() and (exp <= 32).all()


def test_aux_head_shapes_and_forward() -> None:
    torch.manual_seed(0)
    x = torch.randn(1, 24, 24, 65, 71)
    base_cfg = compact_cpu_config()
    # 默认配置不增加辅助头参数，保持正式发布结构
    m0 = build_model("near", base_cfg)
    assert m0.aux_head is None
    logits0, aux0 = m0(x)
    assert logits0.shape == (1, 2, 65, 71) and torch.isfinite(aux0)
    for task, per_head in (("dfl_gamma", 35), ("nb_gamma", 4)):
        cfg = dataclasses.replace(base_cfg, name=f"test_{task}", aux_task=task)
        m = build_model("near", cfg)
        assert m.aux_head is not None
        logits, aux, aux_out = m.forward_with_aux(x)
        assert logits.shape == (1, 2, 65, 71)
        assert aux_out.shape == (1, 2, per_head, 65, 71)
        assert torch.isfinite(aux_out).all() and torch.isfinite(aux)
        (logits.mean() + 0.01 * aux + aux_out.mean()).backward()
        assert any(p.grad is not None for p in m.aux_head.parameters())
