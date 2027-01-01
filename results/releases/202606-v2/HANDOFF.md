# B → C/A 交接：202606-v2（完整 swin_m）

- 模型：4 阶段 Swin-V2 + 3 个局部 MoE block，C=96/192/384/768，depths=2/2/18/2，约 7,155 万参数；输入 2 km × 24 帧 × 27 个严格因果通道。
- 数据/切分：课程 2 km 数据不变，1911/334/349（purged 190）；val-only 校准/阈值，冻结后 test。
- 训练：RTX 4060 Laptop 8GB，CUDA PyTorch 2.12.1+cu130，bf16 AMP，batch 24，8 epoch 预算 / val 早停 patience=3；详见 `compute_smoke_swin_m.json`。
- 发布：`artifacts/202606-v2/`（不覆盖 v1）；报告与审计输入在 `results/releases/202606-v2/`。

## 正式三产品（seed42，逐头 val 校准与阈值）

| 产品 | model_version | 参数量 | val CSI | test CSI | test POD | test FAR | test HSS | test Brier | test ECE | 校准 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `h1x24` | `h1x24-baseline-seed42-swin_m` | 71,547,206 | 0.0105 | 0.0502 | 0.3141 | 0.7614 | 0.0687 | 0.02070 | 0.01687 | isotonic, isotonic, isotonic, isotonic, isotonic, isotonic, isotonic, isotonic, isotonic, isotonic, isotonic, isotonic, isotonic, isotonic, isotonic, isotonic, isotonic, isotonic, isotonic, isotonic, isotonic, isotonic, isotonic, isotonic |
| `h3x8` | `h3x8-baseline-seed42-swin_m` | 71,546,166 | 0.0349 | 0.1163 | 0.4314 | 0.8513 | 0.1585 | 0.04299 | 0.03420 | isotonic, isotonic, isotonic, isotonic, isotonic, isotonic, isotonic, isotonic |
| `near` | `near-baseline-seed42-swin_m` | 71,545,776 | 0.0530 | 0.2334 | 0.7546 | 0.7457 | 0.3500 | 0.02309 | 0.01170 | isotonic, isotonic |

## C 侧切换/回退

```powershell
$env:THUNDER_ARTIFACTS_DIR="artifacts"
$env:LIGHTNING_RELEASE="202606-v2"
python -m server.release bind-audit --version 202606-v2 --source results/releases/202606-v2
python -m server.release check --require-predictions
# 回退：$env:LIGHTNING_RELEASE="202606-v1" 并重新 activate/重启
```

- 已实测：`bind-audit` 成功，`release check --require-predictions` 返回 `status=ready`、`predictions_ready=true`、`verification_ready=true`，`getQuality/getMetrics/listExperiments` 均为 ready；`getMetrics`/`listExperiments` 可直接读取 102 条指标与 16 组实验。
- 旧 `artifacts/202606-v1/` 未修改，可回退。
- A 前端不需要改字段；只需 C 读取 v2 版本。

## 第 5 章对照摘要

- near 单变量（2 种子 test CSI mean±std，详见 `ablation.md` / `experiments.json`）：baseline 0.2223±0.0112、no_moe 0.2090±0.0025、focal 0.2054±0.0042、weighted_bce 0.2170±0.0094、tversky_bce 0.2255±0.0049、dice_bce 0.2299±0.0098。
- 辅助头（完整 swin_m，near，2 种子）：DFL+Gamma test 次数 NLL 0.1374±0.0008、次数 MAE 0.3998±0.0555、Gamma NLL 17.654±0.138、强度 MAE 4.068±0.013；NB+Gamma 0.1368±0.0001、0.2053±0.0026、17.663±0.044、4.061±0.008。
- Transformer 2L4H（2 种子）：test CSI 0.2026±0.0107、Brier 0.02303±0.00049、ECE 0.01194±0.00088；因果掩码未来注意力权重 0、注意力行和最大误差 2.38e-7。
- 辅助头与 Transformer 不进入 artifacts；正式发布仍是三产品概率模型。
- 1 km × 27 通道是 PPT 参考项目口径；课程数据只有 2 km，本版为 2 km × 24 帧 × 27 因果通道，未伪造 1 km。
