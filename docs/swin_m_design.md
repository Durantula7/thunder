# 完整 swin_m 级 Swin-V2 + 局部 MoE 设计与复现说明

本文件记录 **202606-v2** 模型的架构、输入口径、训练配置与复现命令。它不改变旧版 `202606-v1` 的 `compact_cpu` 结果与 `artifacts/202606-v1/`。

## 1. 目标与边界

- 正式训练输入：课程 **2 km** 网格 `65×71`，**24 帧**，**27 个严格因果通道**。
- 27 通道 = 原 24 个已验证因果特征 + 3 个只从 `t-1` 及更早帧计算的特征：
  1. `max_abs_ka_roll_6h`：过去 24 帧（6 h）逐格最大绝对电流 / 100；
  2. `cum_10km_3h`：过去 12 帧（3 h）10 km 邻域累计落雷次数（log1p）；
  3. `trend_1h_vs_prev_1h`：最近 1 h 与再前 1 h 落雷次数的 log 差。
- PPT P21 的 `1 km` 是参考项目输入口径；课程数据包只有 2 km，**本版不将 2 km 插值伪造为 1 km**。若提供真实 1 km 数据，可复用同一模型和输出 2 km 的解码结构。
- 三条产品线分别初始化、训练、保存、校准、选阈值；不是 34 头单模型。

## 2. 架构（`pipeline/swin_m.py`）

```text
输入 [B, 24, 27, 65, 71] → 补零到 96×96 + 有效格点 mask
→ Conv3D(27→16, kernel=(2,2,2), stride=(2,2,2))：24 帧 → 12 时间步，空间 96 → 48
→ 展平时间×通道 12×16=192 → 1×1 卷积到 96
→ Stage1 48×48 C=96  depth=2  heads=3  window=8
→ Patch Merging 48→24, C=192
→ Stage2 24×24 C=192 depth=2  heads=6  window=8
→ Patch Merging 24→12, C=384
→ Stage3 12×12 C=384 depth=18 heads=12 window=6，最后 2 个 block 为局部 MoE
→ Patch Merging 12→6, C=768
→ Stage4 6×6  C=768 depth=2  heads=24 window=6，最后 1 个 block 为局部 MoE
→ U 型解码：6→12（融合 Stage3）→24（融合 Stage2）→48（融合 Stage1）→96
→ 末帧 27 通道 shortcut + 4×4/8×8 多尺度窗口池化 shortcut
→ 1×1 卷积输出 K 个 logit → sigmoid → 裁剪为 [B,K,65,71]
```

- Swin-V2 关键项：
  - 残差后归一化：子层输出先 LayerNorm 再加回主干；
  - scaled cosine attention：`cos(Q,K)/τ + B`，`τ` 可学习并限制 `τ≥0.01`；
  - log-spaced continuous relative position bias：`sign(Δ)·log(1+|Δ|)` 经两层 MLP 输出每头偏置；
  - W-MSA / SW-MSA、循环移位、shift mask、padding mask、DropPath。
- Patch Merging 输出通道链：`96 → 192 → 384 → 768`，分辨率链：`48 → 24 → 12 → 6`。
- 局部 MoE：4 专家 top-2，softmax 后 top-2 权重重新归一化；**先算全部 4 个专家再按 top-2 gather**（与 PPT P29–P30 参考实现一致，不宣称节省 FLOPs）；`L_aux = E·Σ f_i P_i`，`α=0.01`，训练日志记录每层专家负载、路由熵与负载 CV。
- `near` 约 **71,545,776** 参数；`h3x8/h1x24` 仅输出头通道不同（参数略有差异）。
- 可开关项：`--no-grad-checkpoint`、`use_moe=False`（`no_moe` 消融）、辅助头 `aux_task=dfl_gamma|nb_gamma`。

## 3. 训练与评估纪律

- 切分保持 PDF 暂定：`train 1911 / val 334 / test 349`，purged 190；不改切分。
- 特征缓存：`data/processed/swin_m_runs/features_v2_27_fp16.npy`（float32 在加载时转换；gitignored）。
- 训练：AdamW，lr=5e-4，weight_decay=0.05，5% warmup + cosine，grad clip=1.0，dropout=0.1，DropPath=0.1，8 epoch 训练预算、早停 patience=3（配置上限 20 epoch 可复现）；实测 RTX 4060 Laptop 8GB 采用 batch=24、bf16 AMP、不启用梯度检查点（`compute_smoke_swin_m.json` 实测峰值约 5.1GB）。
- 模型选择只用 val：`val BCE` 选最佳 checkpoint；**不读取 test**。
- 校准/阈值只用 val：逐头比较 Platt 与 isotonic（Brier/ECE），按 val CSI 最大逐头选阈值。
- 写 `test_freeze.json` 后才访问 test；每个 run 保存 `test_access_log.json`。
- 正式发布模型预先指定 seed=42；seed=2026 用于双种子波动复验，不按 test 挑种子。
- 训练完成后 `scripts/06_train_swin_m.py` 的 run 记录写入 `results/releases/202606-v2/runs/*.json`，辅助头写入 `ppt5_runs/*.json`，Transformer 基准写入 `transformer_runs/*.json`。

## 4. 实验矩阵

- 概率模型 16 个 run：
  - 三产品 baseline（BCE + 0.01×MoE aux）×2 种子 = 6；
  - near 单变量：`no_moe`、`focal`、`weighted_bce`、`tversky_bce`、`dice_bce` ×2 种子 = 10。
- 次数/强度辅助头 4 个 run：`dfl_gamma`、`nb_gamma` ×2 种子；不进入 artifacts。
- Transformer 基准 2 个 run：2 层 4 头因果 Transformer（d=128、FFN=512、81 token/帧、24 帧=1,944 token、帧级因果 mask、最后一帧解码回 65×71）×2 种子；不替代正式 Swin-MoE 主干。

## 5. 复现命令

```powershell
# 1) GPU 算力门禁（前向/反向/显存/耗时）
python -c "import sys; sys.path.insert(0,'.'); from pipeline.swin_m_train import run_compute_smoke_swin_m; print(run_compute_smoke_swin_m(device='cuda', precision='bf16', batch_sizes=(1,2,4), grad_checkpoint_options=(True,))['pass'])"

# 2) 快速 smoke（隔离输出）
python scripts/06_train_swin_m.py --mode smoke --device cuda --precision bf16 --epochs 1 --batch-size 24 --num-workers 4 --skip-cache --no-grad-checkpoint

# 3) 官方三产品 + 全部 near 消融（16 个概率模型 run）
python scripts/06_train_swin_m.py --mode all --device cuda --precision bf16 --epochs 8 --patience 3 --batch-size 24 --grad-accum 1 --num-workers 4 --no-grad-checkpoint

# 4) 辅助头与 Transformer
python scripts/06_train_swin_m.py --mode aux --device cuda --precision bf16 --epochs 8 --patience 3 --batch-size 24 --grad-accum 1 --num-workers 4 --no-grad-checkpoint
python scripts/06_train_swin_m.py --mode transformer --device cuda --precision bf16 --epochs 8 --patience 3 --batch-size 16 --grad-accum 1 --num-workers 4

# 5) 报告与发布（不覆盖 v1）
python scripts/07_publish_swin_m.py --version 202606-v2

# 6) C 侧绑定同版审计并检查
$env:LIGHTNING_RELEASE='artifacts/202606-v2'
python -m server.release bind-audit --version 202606-v2 --source results/releases/202606-v2
python -m server.release check --require-predictions
```

## 6. 版本与文件

- 新产物：`artifacts/202606-v2/`（不覆盖 `202606-v1`）。
- 新审计与结果的权威版本目录：`results/releases/202606-v2/`（含 `metrics.json`、`experiments.json`、`split.json`、`data_quality.json`、模型卡/评估/消融/PPT5/Transformer/辅助头报告与 run JSON）。
- 任务书根路径 `results/` 与 `figures/` 已对齐为 v2：`metrics.json`、`ablation.md`、`eval_report.md`、`model_card.md`、`figures/calibration/` 等均为 v2 内容；旧 v1 完整归档到 `results/releases/202606-v1/` 与 `figures/releases/202606-v1/`，`artifacts/202606-v1/` 未改。
- `notebooks/02_predict_eval.ipynb` 已更新为读取 v2 根目录结果并执行保存输出。
- 单位：6 月 15 日（第 14 天）仍覆盖 96 帧、演示日校验与 v1 一致。
