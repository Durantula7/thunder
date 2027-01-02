# `results/` 结果目录说明（2027-01-02 对齐任务书）

## 当前正式版本：202606-v2（完整 swin_m）

按任务书交付路径，根目录 `results/` 现在指向 **202606-v2 完整 swin_m**（4 阶段 Swin-V2 + 3 个局部 MoE block，约 7,155 万参数，2 km × 24 帧 × 27 个严格因果通道，RTX 4060 8GB GPU 训练）：

| 任务书交付物 | 根目录路径 | 说明 |
|---|---|---|
| M1 校验记录 | `results/data_check.md`、`data_check.json` | 数据与 v1 相同，46/46 PASS |
| M1 审计 | `results/data_audit.md` | 数据与 v1 相同 |
| M2 性能报告 | `results/bigdata_perf.md` | 数据与 v1 相同 |
| M2 质量门 | `results/data_quality.json` | `version=202606-v2` |
| M2 血缘 | `results/lineage.md` | 血缘说明（任务书允许 `.md` 或血缘图） |
| M3 指标 | `results/metrics.json` | 102 条逐头指标（3 产品 × train/val/test，near + h3x8 + h1x24 共 34 头） |
| M3 消融 | `results/ablation.md`、`ablation_summary.json` | near 6 变体 × 2 种子 + 三产品复验；`figures/ablation/near_ablation_summary.png` |
| M3 评估校准 | `results/eval_report.md` | 逐头 test 指标、校准方式、限制 |
| M3 模型卡 | `results/model_card.md` | 架构、训练配置、指标、PPT/PDF 对齐与限制 |
| M3 校准图 | `figures/calibration/*.png` | v2 三产品 reliability 图（`near_reliability.png` 等） |
| M3 实验记录 | `results/experiments.json`、`results/runs/*.json` | 16 个概率模型 run（三产品双种子 + near 5 个单变量对照 ×2） |
| 发布记录 | `results/official_runs.json`、`publish_info.json`、`artifact_validation_202606-v2.json` | v2 模型索引与校验 |
| PPT 第 5 章 | `results/ppt5_report.md`、`ppt5_count_intensity.md/.json`、`transformer_benchmark.md/.json`、`ppt5_runs/`、`transformer_runs/` | 完整 swin_m 上的损失/MoE/DFL/NB+Gamma/Transformer 对照 |
| GPU 算力门禁 | `results/compute_smoke_swin_m.json` | 4060 8GB 前后向/显存/耗时实测；推荐 batch=24、bf16、约 5.1GB |

对应 v2 的权威版本化副本同时保留在 `results/releases/202606-v2/`（C 侧 `bind-audit --source results/releases/202606-v2` 使用此目录）；根目录是同一内容的任务书路径副本。

## 历史版本：202606-v1（compact_cpu）

旧 `202606-v1` 的审计文件、报告、run 记录与校准图已完整归档到：

```text
results/releases/202606-v1/
figures/releases/202606-v1/
```

`artifacts/202606-v1/` 仍保留在本机，未修改。C 若回退 v1，可将 `LIGHTNING_RELEASE` 设为 `202606-v1`，并执行：

```powershell
python -m server.release bind-audit --version 202606-v1 --source results/releases/202606-v1
```

## 关于 `artifacts/`

- 按任务书交付表，B 的离线交付物是 `scripts/`、`notebooks/`、`results/`、`figures/`。
- 按 PDF 三人开发指南，C/A 实际运行还需要 B 的版本目录 `artifacts/<version>/`（manifest、predictions、labels、events/tables、models）；因此 `artifacts/202606-v2/` 已在本机生成并校验通过（2.86GB，87 个产品日条目、174 个 `.npy`、30 个 events 分区）。
- `artifacts/` 和 `data/` 按项目规定被 `.gitignore` 忽略，不上传公共仓库；跨机器使用需本地拷贝 `artifacts/202606-v2/` 后重新 `bind-audit`。

## Notebook

- `notebooks/01_eda.ipynb`：M1 EDA（数据与 v1 相同）。
- `notebooks/02_predict_eval.ipynb`：已更新并执行，读取根目录 v2 结果，展示正式指标、near 消融均值/波动、辅助头/Transformer 汇总、GPU 算力门禁和校准图。
