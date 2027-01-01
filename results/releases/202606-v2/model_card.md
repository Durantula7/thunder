# 模型卡：完整 swin_m 级 Swin-V2 + 局部 MoE（202606-v2）

- 生成时间：2027-01-01T23:41:35+08:00
- 发布版本：`202606-v2`
- 数据口径：课程 2 km 网格 65×71，15 min 一帧，24 帧输入，**27 个因果通道**，三条产品线分别训练/保存/选阈值。
- 模型结构：4 阶段 Swin-V2（残差后归一化、scaled cosine attention、log-spaced 连续相对位置偏置、W-MSA/SW-MSA、循环移位、patch merging）+ 3 个局部 MoE block（4 专家 top-2，先全算再 gather，aux 0.01）+ 3D 时空卷积 stem（24→12 时间步）+ U 型解码器 + 末帧/多尺度窗口池化 shortcut。
- 训练环境：RTX 4060 Laptop 8GB；CUDA PyTorch 2.12.1+cu130；bf16 AMP；实际采用 batch=24、梯度检查点关闭（`compute_smoke_swin_m.json` 实测单步显存约 5.1GB）；AdamW + 5% warmup + cosine，8 epoch 预算（val 早停 patience=3）。

## 与 PPT / PDF 的对齐和边界

| PPT 第 5 章参考 | 本次实现 | 说明 |
|---|---|---|
| 输入 [B,24,27,H,W] | [B,24,27,65,71] | 27 通道 = 原 24 因果特征 + 3 个严格 t-1 及更早的特征；2 km 课程数据 |
| swin_m Swin-MoE | 4 阶段 C=96/192/384/768，depths=2/2/18/2，heads=3/6/12/24 | PPT 未给 swin_m 层表，本模型按此固定表实现；实际参数以代码为准 |
| 部分 FFN 局部 MoE | Stage3 最后 2 个 + Stage4 最后 1 个 block，共 3 个 MoE block | 4 专家 top-2，无容量因子、不丢 token，先算全部专家再 gather |
| 解码回 2 km 网格 + shortcut | 逐级上采样 + 4 级 skip + 末帧 + 4×4/8×8 窗口池化 shortcut | 输出裁剪回 65×71 |
| 1 km 参考输入 | **未伪造** | 课程数据包仅有 2 km 网格；若提供真实 1 km 数据，可改输入分辨率后复用同一 backbone/decoder |

## 训练与评估纪律

- 切分：PDF 暂定 1911 / 334 / 349，purged 190；训练只用 train，模型选择与校准/阈值只用 val，test 冻结后才访问。
- 每条产品线各自初始化、各自训练、各自校准、各自保存；seed 42 事先指定为正式发布，seed 2026 用于双种子波动复验。
- 概率校准：逐头在 val 上比较 Platt 与 isotonic，按 val Brier/ECE 选择；阈值按 val CSI 最大逐头选择。
- 模型选择：按 val BCE（阈值无关）选最佳 checkpoint，早停 patience=3（配置上限 8 epoch；个别 run 按 val 提前停止）；不读取 test。

## 正式模型参数与测试指标（宏平均，threshold/calibration 来自 val）

| 产品 | 模型版本 | 参数量 | 训练秒 | val CSI | test CSI | test POD | test FAR | test HSS | test Brier | test ECE | 校准 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `h1x24` | `h1x24-baseline-seed42-swin_m` | 71,547,206 | 159.6 | 0.0105 | 0.0502 | 0.3141 | 0.7614 | 0.0687 | 0.02070 | 0.01687 | isotonic, isotonic, isotonic, isotonic, isotonic, isotonic, isotonic, isotonic, isotonic, isotonic, isotonic, isotonic, isotonic, isotonic, isotonic, isotonic, isotonic, isotonic, isotonic, isotonic, isotonic, isotonic, isotonic, isotonic |
| `h3x8` | `h3x8-baseline-seed42-swin_m` | 71,546,166 | 308.9 | 0.0349 | 0.1163 | 0.4314 | 0.8513 | 0.1585 | 0.04299 | 0.03420 | isotonic, isotonic, isotonic, isotonic, isotonic, isotonic, isotonic, isotonic |
| `near` | `near-baseline-seed42-swin_m` | 71,545,776 | 316.5 | 0.0530 | 0.2334 | 0.7546 | 0.7457 | 0.3500 | 0.02309 | 0.01170 | isotonic, isotonic |

## 限制与未完成事项

- 样本只有 1,911 个训练起报帧，完整 swin_m 参数量大，存在过拟合风险；是否优于 compact_cpu 由实测指标决定，不作业务提升保证。
- PPT 的 1 km × 27 通道为参考项目口径；本版按要求仅使用课程 2 km 数据，未把 1 km 数据伪造出来。
- 目标不是单塔定位；2 km 格点概率不能解释为杆塔雷击定位或跳闸概率。
- 辅助头 DFL/NB+Gamma 及 Transformer 基准不进入正式发布概率产物，只在第 5 章报告中对照。
- 训练日志、每 run 配置、显存峰值、随机种子与校准/冻结文件见 `results/releases/202606-v2/runs/` 及 artifacts model archive。
