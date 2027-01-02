# PPT 第 5 章覆盖报告：完整 swin_m GPU 实现（202606-v2）

- 生成时间：2027-01-02T08:20:59+08:00
- 本报告对应完整 4 阶段 swin_m 级 Swin-V2 + 局部 MoE（约 7,100 万参数）在 4060 8GB 上通过 27 通道 2 km 课程数据真实训练的结果。
- 正式发布只使用概率模型；辅助头与 Transformer 基准不进入 artifacts。

## 1. 结构与损失覆盖

| 项目 | 本次实现 |
|---|---|
| 4 阶段 Swin-V2 | C=96/192/384/768，depths=2/2/18/2，heads=3/6/12/24，windows=8/8/6/6，mlp_ratio=4 |
| Swin 组件 | W-MSA / SW-MSA、循环移位、shift mask、padding mask、Patch Merging |
| Swin-V2 改进 | 残差后归一化、scaled cosine attention（τ 可学习）、log-spaced continuous relative position bias |
| 局部 MoE | Stage3 最后 2 + Stage4 最后 1 个 block，共 3 个 MoE block；4 专家 top-2；先全算再 gather；aux loss E·Σf_iP_i（0.01） |
| 3D 时空嵌入 | Conv3D 27→16，k=s=2，24 帧→12 时间步；展平后进入 2D Swin |
| 解码与 shortcut | 4 级上采样 + skip 融合 + 末帧 shortcut + 4×4/8×8 多尺度窗口池化 |
| 概率损失 | BCE、weighted BCE、Focal、Tversky+BCE、Dice+BCE 全部在完整 swin_m 上重跑对照 |
| 次数/强度 | DFL 33 箱 + Gamma、NB + Gamma 辅助头在完整 swin_m 上重跑 |
| Transformer | 2 层 4 头因果 Transformer Encoder 在完整 27 通道数据上真实训练对照（见 transformer_benchmark） |

## 2. 正式概率模型结果（seed42）

| 产品 | 参数量 | val CSI | test CSI | test Brier | test ECE | 训练秒 |
|---|---:|---:|---:|---:|---:|---:|
| `h1x24` | 71,547,206 | 0.0105 | 0.0502 | 0.02070 | 0.01687 | 159.6 |
| `h3x8` | 71,546,166 | 0.0349 | 0.1163 | 0.04299 | 0.03420 | 308.9 |
| `near` | 71,545,776 | 0.0530 | 0.2334 | 0.02309 | 0.01170 | 316.5 |

## 3. near 单变量对照（2 种子）

详见 `ablation.md` 与 `experiments.json`。

## 4. 次数/强度辅助头

test 次数 NLL：DFL 0.1374±0.0008，NB 0.1368±0.0001；次数 MAE：DFL 0.3998±0.0555，NB 0.2053±0.0026。
详见 `ppt5_count_intensity.md/.json`。

## 5. 边界

- 1 km × 27 通道在 PPT 中是参考项目输入；课程数据只有 2 km，本版输入为 2 km × 24 帧 × 27 个因果通道（新增 3 个特征），未伪造 1 km 数据。
- 模型训练日志、显存峰值和 27 通道定义见各 run config 与 `docs/swin_m_design.md`。
- 任何对比提升/未提升均以 test 实际值为准；test 未参与任何训练/校准/阈值选择。
