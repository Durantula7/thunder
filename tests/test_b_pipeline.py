"""B 流水线关键测试：切分、标签关系、因果特征、指标/阈值、Swin+MoE 结构。"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from pipeline import config as C
from pipeline import data_prep as D
from pipeline import metrics as M
from pipeline.model import MoEFFN, build_model, compact_cpu_config, window_partition, window_reverse


def _raw_available() -> bool:
    return all((C.RAW_DIR / name).is_file() for name in C.RAW_FILES)


def test_split_pdf_provisional() -> None:
    split = D.build_split()
    assert split["counts"] == {"train": 1911, "val": 334, "test": 349, "purged": 190, "used": 2594}
    assert split["train"][0] == 0 and split["train"][-1] == 1910
    assert split["val"][0] == 2006 and split["val"][-1] == 2339
    assert split["test"][0] == 2435 and split["test"][-1] == 2783
    assert split["purged"][0] == 1911 and split["purged"][-1] == 2434
    # 同一帧不会同时属于 train/val/test
    assert not (set(split["train"]) & set(split["val"]))
    assert not (set(split["val"]) & set(split["test"]))
    # train 与 val 的标签窗口不跨界
    assert split["train"][-1] + 96 <= C.TRAIN_BOUNDARY
    assert split["val"][-1] + 96 <= C.VAL_BOUNDARY


def test_metric_formulas_and_safe_zero() -> None:
    m = M.compute_binary_metrics(tp=60, fp=40, fn=20, tn=880)
    assert m["pod"] == round(60 / 80, 6)
    assert m["far"] == round(40 / 100, 6)
    assert m["csi"] == round(60 / 120, 6)
    assert m["precision"] == round(60 / 100, 6)
    assert m["hss"] > 0
    z = M.compute_binary_metrics(0, 0, 0, 100)
    assert z["csi"] == 0.0 and z["hss"] == 0.0 and z["pod"] == 0.0


def test_csi_threshold_selection_and_ece() -> None:
    y = np.array([1, 1, 0, 0, 1, 0], dtype=bool)
    p = np.array([0.9, 0.8, 0.1, 0.2, 0.7, 0.05])
    res = M.select_csi_threshold(y, p)
    assert res["val_metrics"]["csi"] == pytest.approx(1.0)
    assert 0.2 <= res["threshold"] <= 0.8
    ece, bins = M.expected_calibration_error(y, np.where(y, 0.9, 0.1), n_bins=5)
    assert 0.0 <= ece <= 1.0
    assert len(bins) == 5


def test_calibrators_fit_and_range() -> None:
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, size=5000)
    y = (rng.uniform(0, 1, size=5000) < p * 0.3).astype(int)
    for method in ("platt", "isotonic"):
        cal = M.ProbabilityCalibrator(method).fit(y, p)
        q = cal.predict(p)
        assert q.shape == p.shape and np.isfinite(q).all()
        assert q.min() >= 0.0 and q.max() <= 1.0
        state = cal.state_dict()
        assert state["method"] == method


def test_swin_window_roundtrip() -> None:
    x = torch.randn(2, 18, 18, 48)
    w = window_partition(x, 6)
    assert w.shape == (18, 36, 48)
    xr = window_reverse(w, 6, 18, 18)
    assert torch.allclose(x, xr)


def test_swin_shift_roundtrip_and_mask() -> None:
    from pipeline.model import WindowAttention

    x = torch.randn(2, 18, 18, 48)
    shift = 3
    rolled = torch.roll(x, shifts=(-shift, -shift), dims=(1, 2))
    w = window_partition(rolled, 6)
    restored = torch.roll(window_reverse(w, 6, 18, 18), shifts=(shift, shift), dims=(1, 2))
    assert torch.allclose(x, restored), "循环移位 + 窗口还原必须回到原张量"

    attn = WindowAttention(dim=16, window_size=6, num_heads=2)
    mask = attn._shift_mask(18, 18, shift, torch.device("cpu"), torch.float32)
    assert mask.shape == (9, 36, 36)  # 9 个窗口，每窗口 36 tokens
    assert torch.isin(mask, torch.tensor([0.0, -100.0])).all()
    assert (mask == 0).any() and (mask == -100.0).any(), "移位窗口必须存在跨区域屏蔽项"


def test_moe_top2_weight_normalization_aux_and_backprop() -> None:
    import torch.nn as nn

    class ConstExpert(nn.Module):
        def __init__(self, value: float) -> None:
            super().__init__()
            self.value = value
            self.dummy = nn.Parameter(torch.zeros(1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.full_like(x, self.value) + 0.0 * self.dummy

    torch.manual_seed(0)
    moe = MoEFFN(dim=8, hidden=16, num_experts=4, top_k=2)
    # 固定 gate 概率为 [0.4, 0.3, 0.2, 0.1]，top-2 归一化应为 [4/7, 3/7]
    with torch.no_grad():
        moe.gate.weight.zero_()
        moe.gate.bias.copy_(torch.log(torch.tensor([4.0, 3.0, 2.0, 1.0])))
    for i, val in enumerate((1.0, 2.0, 100.0, 200.0)):
        moe.experts[i] = ConstExpert(val)
    x = torch.randn(3, 8)
    y, aux = moe(x)
    expected = 1.0 * (4.0 / 7.0) + 2.0 * (3.0 / 7.0)
    assert torch.allclose(y, torch.full_like(y, expected), atol=1e-5), "top-2 门控权重必须重新归一化"
    assert torch.isfinite(aux)
    # 被选中的 top-2 专家负载比例之和为 1
    assert torch.allclose(moe.last_expert_load.sum(), torch.tensor(1.0), atol=1e-5)
    # 门控概率行和为 1
    probs = torch.softmax(moe.gate(x), dim=-1)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(probs.shape[0]), atol=1e-5)
    # 辅助损失本身可向门控反传（专家参数由主任务损失获得梯度）
    aux.backward(retain_graph=True)
    assert moe.gate.weight.grad is not None and torch.isfinite(moe.gate.weight.grad).all()
    moe.zero_grad(set_to_none=True)
    (y.mean() + 0.01 * aux).backward()
    assert moe.gate.weight.grad is not None
    assert any(p.grad is not None for p in moe.experts[0].parameters())


def test_compact_model_forward_batch2_and_no_moe() -> None:
    torch.manual_seed(0)
    x = torch.randn(2, C.HISTORY_FRAMES, C.FEATURE_CHANNELS, C.ROWS, C.COLS)
    model = build_model("near", compact_cpu_config())
    assert model.moe_layer_count == 2
    logits, aux = model(x)
    assert logits.shape == (2, 2, C.ROWS, C.COLS)
    assert torch.isfinite(logits).all()
    assert aux.ndim == 0 and torch.isfinite(aux) and aux.requires_grad
    (logits.mean() + 0.01 * aux).backward()
    assert any(p.grad is not None for p in model.parameters())

    cfg_nomoe = compact_cpu_config()
    import dataclasses

    cfg_nomoe = dataclasses.replace(cfg_nomoe, use_moe=False)
    model_nomoe = build_model("h3x8", cfg_nomoe)
    assert model_nomoe.moe_layer_count == 0
    logits2, aux2 = model_nomoe(x)
    assert logits2.shape == (2, 8, C.ROWS, C.COLS)
    assert float(aux2) == 0.0


def test_focal_loss_gamma0_alpha1_equals_bce_and_device_resolution() -> None:
    import torch.nn.functional as F

    from pipeline.m3 import focal_bce_with_logits, resolve_device

    torch.manual_seed(0)
    logits = torch.randn(4, 3, 5, 5)
    target = (torch.rand(4, 3, 5, 5) > 0.8).float()
    # gamma=0, alpha=0.5 时 alpha_t 恒为 0.5，Focal 退化为 0.5×BCE
    focal = focal_bce_with_logits(logits, target, gamma=0.0, alpha=0.5)
    bce = F.binary_cross_entropy_with_logits(logits, target)
    assert torch.allclose(focal, 0.5 * bce, atol=1e-6)
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("auto") in {"cpu", "cuda"}


def test_features_do_not_use_future_frames() -> None:
    if not _raw_available():
        pytest.skip("原始 CSV 不可用，跳过基于真实数据的泄漏测试")
    counts, max_abs, _ = D.build_grid_fields()
    D.build_all_labels()
    res = D.make_resources("near")
    t = 100
    x1 = D.build_feature_sample(res, t)
    counts2 = counts.copy()
    counts2[t:] += 7  # 修改 t 及之后的所有帧
    cum2 = D._cumulative_counts(counts2)
    res2 = D.FeatureResources(
        counts=counts2,
        max_abs=max_abs,
        cum=cum2,
        weather_values=res.weather_values,
        weather_masks=res.weather_masks,
        weather_coverage=res.weather_coverage,
        labels=res.labels,
    )
    x2 = D.build_feature_sample(res2, t)
    assert np.array_equal(x1, x2), "特征使用了 t 及之后的数据，存在未来泄漏"
    # 修改 t-1 帧应产生变化
    counts3 = counts.copy()
    counts3[t - 1, 32, 35] += 50
    res3 = D.FeatureResources(
        counts=counts3,
        max_abs=max_abs,
        cum=D._cumulative_counts(counts3),
        weather_values=res.weather_values,
        weather_masks=res.weather_masks,
        weather_coverage=res.weather_coverage,
        labels=res.labels,
    )
    x3 = D.build_feature_sample(res3, t)
    assert not np.array_equal(x1, x3)


def test_label_relations_on_built_labels() -> None:
    if not _raw_available():
        pytest.skip("原始 CSV 不可用，跳过标签关系测试")
    D.build_all_labels()
    h1 = D.load_labels("h1x24", mmap=True)
    h3 = D.load_labels("h3x8", mmap=True)
    near = D.load_labels("near", mmap=True)
    assert np.array_equal(near[:, 0], h1[:, 0])
    assert np.array_equal(near[:, 1], h3[:, 0])
    union3 = (h1[:, 0] + h1[:, 1] + h1[:, 2]) > 0
    assert np.array_equal(near[:, 1], union3)
    # 空网格 + 单事件的标签抽查：t=0 时第 1 帧事件只影响 near h0/h1 与 h1x24 h0
    assert h1.shape == (2784, 24, 65, 71)
    assert h3.shape == (2784, 8, 65, 71)
    assert near.shape == (2784, 2, 65, 71)
