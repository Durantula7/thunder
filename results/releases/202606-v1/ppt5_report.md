# PPT 第 5 章覆盖报告（B / M3）

- 生成时间：2026-12-31T11:03:16+08:00
- 数据版本：雷电风险预测学生实验数据包 v2（课程清洁版，2 km，15 min，虚拟时间 2026-06）
- 负责人：B（M3 风险预测与评估）
- 口径：所有数值来自本机真实 CSV 重建/真实训练；test 只作最终报告，不用于结构选择或调参。

## 0. 覆盖结论

| PPT 页码 | 内容 | 实现 / 证据 | 状态 |
|---|---|---|---|
| P20–P21 | 三条产品线头与标签、参考主干 | 2 km / 24 帧 × 24 通道（PDF 第 3 页口径）；Swin-V2 风格 + 局部 MoE 正式基线 | ✅ 已实现（compact CPU 配置） |
| P22–P26 | Transformer Encoder：81 token、pre-LN、因果掩码、FFN 4d、多头注意力 | `pipeline/ppt5.py`：2 层 4 头 d=128、d_k=32、FFN 4d；核验行和与未来权重 | ✅ 已实现并数值核验（演示/核验模块） |
| P27–P28 | Swin：W-MSA/SW-MSA、循环移位、mask、相对位置偏置、patch merging | `pipeline/model.py` 正式主干；`pipeline/ppt5.py` 形状链 16→8→4→2 | ✅ 已实现并核验 |
| P29–P31 | MoE：4 专家 top-2、门控归一、先全算再 gather、aux loss 0.01、消融 | `pipeline/model.py`；`results/ablation.md`（no_moe 双种子） | ✅ 已实现并消融 |
| P32–P34 | BCE（稳定写法、梯度 p−y）、加权 BCE、Focal | `pipeline/losses.py` 数值核验；near 双种子对照 | ✅ 已实现并对照 |
| P35 | Dice / Tversky（α=0.82, β=0.18, pos_weight=5） | `pipeline/losses.py`；near 双种子 `tversky_bce` / `dice_bce` 对照 | ✅ 已实现并对照 |
| P36 | Brier 与 Murphy 分解、ECE、可靠性图 | `pipeline/losses.py`、`pipeline/metrics.py`；官方 near test 分解 + 校准图 | ✅ 已实现并核验 |
| P37 | DFL：33 个有序箱、相邻箱线性插值 | `pipeline/losses.py` + near 辅助头 `dfl_gamma` 双种子实验 | ✅ 已实现并训练对照 |
| P38 | NB 次数分布、Gamma 强度分布、n≥2 平滑 L1 辅助项 | `pipeline/losses.py` + near 辅助头 `nb_gamma` 双种子实验 | ✅ 已实现并训练对照 |
| P39 | 多任务组合与单变量检查表、报告负结果 | `results/ablation.md`、`results/ppt5_count_intensity.md`、本节 | ✅ 如实报告 |

> 边界说明：Transformer 与 DFL/NB/Gamma 属于任务书 M3 的“可选扩展”，按老师要求纳入覆盖；它们不改变正式发布 `artifacts/202606-v1/` 的 Swin+MoE 概率模型（PDF 第 3 页基线），发布产物与官方指标保持不变。

## 1. 结构与算子核验（`results/ppt5_coverage.json`）

- 总结论：**PASS**（生成时间 2026-12-31T11:03:14+08:00）

### 1.1 Transformer 因果编码器（PPT P22–P26）

- 配置：2 层、4 头、d_model=128、d_k=32、FFN 隐藏维=512；72×72 → 8×8 patch → 81 token/帧，T=24 时 1944 token。
- 核验形状：`[1, 162, 128]`（T=2 时 162 token）；单帧 81 token；参数量 638,848。

| 层 | 注意力形状 | 行和最大误差 | 未来位置最大权重 | 结论 |
|---|---|---:|---:|---|
| 0 | `[1, 4, 162, 162]` | 2.384e-07 | 0.000e+00 | PASS |
| 1 | `[1, 4, 162, 162]` | 2.384e-07 | 0.000e+00 | PASS |

- 结论：因果掩码下每行注意力和为 1，未来位置权重严格为 0（含跨帧 token）。

### 1.2 Swin 组件（PPT P27–P28）

- 窗口划分形状：`[18, 36, 48]`（18×18，window=6 → 9 窗口 × 36 token）；移位 mask 形状：`[9, 36, 36]`。
- patch merging 形状链：`[[1, 8, 8, 192], [1, 4, 4, 384], [1, 2, 2, 768]]`（16×16×96 → 8×8×192 → 4×4×384 → 2×2×768）。
- 核验项：`{"window_partition_shape": true, "window_reverse_roundtrip": true, "shift_roundtrip": true, "shift_mask_shape": true, "shift_mask_has_blocked_and_zero": true, "patch_merging_chain": true, "pad_65x71_to_72": true, "patches_72_with_8": true}` → **PASS**。

### 1.3 MoE（PPT P29–P31）

- 4 专家 top-2；门控行和最大误差 1.19e-07；top-2 权重归一误差 5.96e-08；aux loss 与手算公式误差 0.00e+00。
- aux loss = 0.999905；专家负载 = [0.2344, 0.2422, 0.2812, 0.2422]；辅助损失反传门控、主损失反传专家均通过；核验项 `{"four_experts_top2": true, "gate_softmax_rows_sum_1": true, "top2_weights_renormalized": true, "aux_formula_matches": true, "aux_backprop_to_gate": true, "task_backprop_to_experts": true}` → **PASS**。

### 1.4 损失与概率诊断函数数值核验（PPT P33–P38）

| 项目 | 关键数值 | 结论 |
|---|---|---|
| BCE 稳定公式 / 梯度 p−y | 公式误差 0.00e+00；梯度误差 4.66e-10 | PASS |
| 加权 BCE (pos_weight=5) | 全正例 logit=0 时 loss=3.465736，期望 3.465736 | PASS |
| Focal (γ=2, α=0.25) | 与手算公式误差 0.00e+00；γ=0,α=0.5 退化为 0.5×BCE | PASS |
| Dice / Tversky | α=β=0.5 与 Dice 误差 0.00e+00；Tversky+BCE(0.82/0.18, w=5) loss=2.465845 | PASS |
| Brier / Murphy 分解 | Brier=0.2598，Reliability=0.1144，Resolution=0.0200，Uncertainty=0.1655；恒等误差 5.55e-17 | PASS |
| DFL (33 箱) | 箱数 33，对数箱起点 10.5，最大 400.0；loss=4.044019 vs 手算 4.044019 | PASS |
| Negative Binomial | 公式最大误差 0.00e+00；α=1e7 与 Poisson 极限误差 1.90e-07 | PASS |
| Gamma 强度 | 充分统计量公式误差 0.00e+00；n≥2 平滑 L1=0.008572；n<2 时为 0 | PASS |

### 1.5 官方 near 模型 test 的 Brier 分解（仅诊断）

模型版本：`near-baseline-seed42-compact_cpu`；test 349 帧；官方 near 校准概率的 Murphy 分解，仅作诊断；不用于调参/再校准。

| 头 | 头名 | Brier | Reliability | Resolution | Uncertainty | 恒等误差 | 未校准 Brier |
|---|---|---:|---:|---:|---:|---:|---:|
| 0 | h0_0_1h | 0.01434 | 0.00071 | 0.00304 | 0.01666 | 1.73e-18 | 0.01397 |
| 1 | h1_0_3h | 0.03331 | 0.00407 | 0.00933 | 0.03857 | 6.94e-18 | 0.03001 |

> 说明：校准后的 Brier/ECE 在 test 上高于未校准（val→test 基准率漂移），分解仅用于展示校准偏差与区分能力，不用于重新调参。

## 2. 概率头损失函数单变量对照（near，双种子）

同一 Swin+MoE 主干、同一 train/val/test、同一优化器/学习率/batch/训练步数（1 epoch=956 步），只改变概率头损失：
- `baseline`：BCE + 0.01×MoE aux loss；
- `focal`：Focal（γ=2，α=0.25）；
- `weighted_bce`：加权 BCE（pos_weight=5）；
- `tversky_bce`：Tversky（α=0.82，β=0.18）+ 加权 BCE（pos_weight=5）；
- `dice_bce`：BCE + 0.5×Dice 辅助项；
- `no_moe`：去掉局部 MoE（结构对照，非损失对照）。

| 变体 | 种子 (n) | val CSI | test CSI mean ± std | POD | FAR | HSS | Brier mean ± std | ECE | 参数量 | 训练秒 | 推理 ms/帧 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 2026, 42 (2) | 0.0456 | 0.2104 ± 0.0100 | 0.7233 | 0.7681 | 0.3171 | 0.0241 ± 0.0002 | 0.0134 | 423,974 | 67.29 | 18.356 |
| `no_moe` | 2026, 42 (2) | 0.0483 | 0.2027 ± 0.0066 | 0.7625 | 0.7831 | 0.3057 | 0.0239 ± 0.0001 | 0.0128 | 283,854 | 70.36 | 19.34 |
| `focal` | 2026, 42 (2) | 0.0436 | 0.1893 ± 0.0076 | 0.7306 | 0.7881 | 0.2856 | 0.0243 ± 0.0003 | 0.0132 | 423,974 | 77.67 | 20.312 |
| `weighted_bce` | 2026, 42 (2) | 0.0485 | 0.2126 ± 0.0188 | 0.7302 | 0.7670 | 0.3201 | 0.0240 ± 0.0001 | 0.0126 | 423,974 | 118.97 | 28.113 |
| `tversky_bce` | 2026, 42 (2) | 0.0490 | 0.2264 ± 0.0018 | 0.6932 | 0.7487 | 0.3413 | 0.0242 ± 0.0000 | 0.0140 | 423,974 | 106.55 | 24.023 |
| `dice_bce` | 2026, 42 (2) | 0.0450 | 0.2106 ± 0.0019 | 0.7052 | 0.7674 | 0.3183 | 0.0242 ± 0.0001 | 0.0134 | 423,974 | 87.19 | 17.113 |

> 所有变体均在 val 上逐头比较 Platt/isotonic 并按 val CSI 选阈值，冻结后才读 test；指标为测试段宏平均。损失对照的差异如实报告，未在 test 上做事后挑选。

## 3. 次数 / 强度辅助头：DFL vs NB + Gamma（near，双种子）

- 目标口径：near 两个头（0–1 h 用 4 帧窗口，0–3 h 用 12 帧窗口），逐格统计 `in_grid=1` 落雷次数 n、平均雷电流强度 mean|I|、平均 log 强度 meanlog|I|（由原始 CSV 真实重建）。
- 训练集统计：最大窗口次数 487；n≥1 格点比例 0.036159；n≥2 格点比例 0.018444；DFL 33 箱、空箱数 0。
- 训练目标：`prob BCE + 0.2×次数损失 + 0.05×Gamma NLL + 0.02×n≥2 平滑L1 + 0.01×MoE aux`；两变体只改变次数损失：`dfl_gamma` 用 DFL，`nb_gamma` 用 NB。

| 变体 | 种子 (n) | test 次数 NLL mean ± std | test 次数 MAE mean ± std | test Gamma NLL mean ± std | test 强度 MAE mean ± std | val 次数 NLL | 参数量 | 训练秒 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `dfl_gamma` | 2026, 42 (2) | 0.1397 ± 0.0003 | 0.6701 ± 0.0673 | 17.7571 ± 0.1323 | 3.7470 ± 0.0627 | 0.0492 | 425,724 | 68.29 |
| `nb_gamma` | 2026, 42 (2) | 0.1482 ± 0.0001 | 0.2685 ± 0.0608 | 17.8677 ± 0.0429 | 3.6933 ± 0.0069 | 0.0501 | 424,174 | 99.98 |

- 结论（如实）：两变体为同主干、同数据、同切分、同预算的单变量对照，差异只来自次数头 DFL vs NB；本机 CPU 1 epoch 受限训练下未对辅助头做任何 test 调参。test 次数 NLL：DFL 0.1397±0.0003，NB 0.1482±0.0001；次数 MAE：DFL 0.6701±0.0673，NB 0.2685±0.0608。
- 详细结果与逐 run 记录见 `results/ppt5_count_intensity.md`、`results/ppt5_count_intensity.json`、`results/ppt5_dfl_bins.json`。

## 4. 与正式发布的关系和限制

- 正式发布 `artifacts/202606-v1/` 仍为 PDF 第 3 页指定的 Swin-V2 风格 + 局部 MoE 概率模型（`h1x24` / `h3x8` / `near` 三产品独立训练、独立校准、独立阈值），官方指标未因本章扩展改变。
- Transformer 编码器（2 层 4 头、因果掩码）作为 PPT 第 5 章结构与数值核验模块实现于 `pipeline/ppt5.py`，未接入正式概率模型；它是可选扩展，不替代正式主干。
- DFL / NB / Gamma 次数/强度辅助头实验只用于覆盖 PPT P37–P38 与展示单变量对照，不写入正式发布 manifest，也不影响 C 读取的概率/标签契约。
- 本机为 CPU-only（PyTorch 2.12.1+cpu），发布模型使用 compact_cpu 紧凑配置、1 epoch/956 步；PPT 参考的 swin_m 规模与大尺度 1 km/27 通道为参考口径，未宣称复现其规模。
- 所有扩展实验 test 仅用于最终报告；负结果/未提升项均保留在 `results/ablation.md` 与本报告。

## 5. 复现命令

```powershell
python scripts/04_ppt5_verify.py                 # 结构/损失数值核验 -> results/ppt5_coverage.json + ppt5_report.md
python scripts/03_train_experiment.py --steps 956 --seeds 42 2026 --variants weighted_bce tversky_bce dice_bce
python scripts/05_train_ppt5_aux.py --steps 956 --seeds 42 2026
python scripts/04_ppt5_verify.py                 # 重新汇总报告
python -m pytest tests -q
```
