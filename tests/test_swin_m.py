from __future__ import annotations

import numpy as np
import torch

from pipeline import config as C
from pipeline import data_prep as D
from pipeline.swin_m import build_swin_m, swin_m_config
from pipeline.transformer_baseline import Transformer2L4H, TransformerConfig


def test_feature_v2_27_is_causal_and_prefix_matches_v1():
    shape = (C.ORIGIN_FRAMES, C.ROWS, C.COLS)
    counts = np.zeros(shape, dtype=np.int32)
    counts[30:35] = 2
    r = D.FeatureResources(
        counts=counts,
        max_abs=counts.astype(np.float32) * 10,
        cum=D._cumulative_counts(counts),
        weather_values=np.zeros((720, 5, C.ROWS, C.COLS), np.float32),
        weather_masks=np.zeros((720, 5, C.ROWS, C.COLS), bool),
        weather_coverage=np.zeros((720, C.ROWS, C.COLS), bool),
        labels=np.zeros((C.ORIGIN_FRAMES, 1, C.ROWS, C.COLS), np.uint8),
    )
    x1 = D.build_feature_sample(r, 30, feature_set="v1_24")
    x2 = D.build_feature_sample(r, 30, feature_set="v2_27")
    assert x1.shape == (24, 24, 65, 71)
    assert x2.shape == (24, 27, 65, 71)
    assert np.array_equal(x1, x2[:, :24])
    assert len(D.FEATURE_NAMES_V2) == 27
    # 修改 t 及未来帧不能改变起报 t 的特征
    counts[30:40] = 999
    r.cum = D._cumulative_counts(counts)
    r.max_abs[30:40] = 999
    r.weather_values[8:] = 99
    x2b = D.build_feature_sample(r, 30, feature_set="v2_27")
    assert np.array_equal(x2, x2b)


def test_swin_m_shape_moe_aux_and_grad():
    cfg = swin_m_config(
        depths=(1, 1, 2, 1),
        moe_blocks=((), (), (1,), (0,)),
        decoder_dim=64,
        dropout=0.0,
        drop_path=0.0,
        grad_checkpoint=False,
    )
    model = build_swin_m("near", cfg)
    assert model.num_outputs == 2
    assert model.moe_layer_count == 2
    x = torch.randn(1, 24, 27, 65, 71)
    logits, aux = model(x)
    assert tuple(logits.shape) == (1, 2, 65, 71)
    assert aux.ndim == 0 and torch.isfinite(aux)
    loss = logits.mean() + 0.01 * aux
    loss.backward()
    gate_grads = [
        blk.ffn.gate.weight.grad
        for stage in (model.stage1, model.stage2, model.stage3, model.stage4)
        for blk in stage.blocks
        if getattr(blk, "use_moe", False)
    ]
    assert gate_grads and all(g is not None and torch.isfinite(g).all() and g.abs().sum() > 0 for g in gate_grads)
    for stage in (model.stage1, model.stage2, model.stage3, model.stage4):
        for blk in stage.blocks:
            if getattr(blk, "use_moe", False):
                for expert in blk.ffn.experts:
                    g = expert.fc1.weight.grad
                    assert g is not None and torch.isfinite(g).all()
    summary = model.routing_summary()
    assert summary["layers"] and all(abs(sum(layer["load"]) - 1.0) < 1e-5 for layer in summary["layers"])


def test_swin_m_stage_resolutions_and_output_heads():
    cfg = swin_m_config(
        depths=(1, 1, 1, 1),
        moe_blocks=((), (), (), ()),
        decoder_dim=64,
        dropout=0.0,
        drop_path=0.0,
        grad_checkpoint=False,
    )
    for product, k in (("near", 2), ("h3x8", 8), ("h1x24", 24)):
        model = build_swin_m(product, cfg)
        assert model.resolutions == [48, 24, 12, 6]
        assert model.stage_dims == [96, 192, 384, 768]
        x = torch.randn(1, 24, 27, 65, 71)
        logits, aux = model(x)
        assert tuple(logits.shape) == (1, k, 65, 71)
        assert torch.isfinite(logits).all()


def test_transformer_2l4h_causal_attention():
    cfg = TransformerConfig(time_steps=4, d_model=32, num_heads=4, num_layers=1, ffn_dim=64, dropout=0.0)
    model = Transformer2L4H(cfg, 2)
    x = torch.randn(1, 4, 27, 65, 71)
    logits, attns = model.forward_with_attn(x)
    assert tuple(logits.shape) == (1, 2, 65, 71)
    assert attns and tuple(attns[0].shape) == (1, 4, cfg.time_steps * 81, cfg.time_steps * 81)
    frames = torch.arange(cfg.time_steps).repeat_interleave(81)
    future = frames[None, :] > frames[:, None]
    a = attns[0].detach()
    assert float(a.masked_select(future[None, None].expand_as(a)).abs().max()) < 1e-8
    assert float((a.sum(dim=-1) - 1).abs().max()) < 1e-5
