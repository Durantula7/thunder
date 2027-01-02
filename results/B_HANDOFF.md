# B → C / A 交接摘要（2026-12-31）

> 分工依据：《雷电风险预测与智能研判_三人开发指南》PDF（B = M1、M2 汇总、M3）。本文件只读说明；所有数值来自本地真实 CSV 重建与真实训练，不使用示例数字写死业务结果。

## 1. 正式发布版本

- 版本：`202606-v1`（`B_RELEASE_VERSION` 默认值）
- 发布目录：`artifacts/202606-v1/`（**已被 `.gitignore` 忽略，仅本地/局域网交接，不随 git 推送**）
- manifest：`artifacts/202606-v1/manifest.json`（`schema="v1"`, `shape=[65,71]`, 87 个产品×日期条目）
- 校验结果：`results/artifact_validation_202606-v1.json`（`ok=true`，174 个 `.npy`，首末日深度值域检查通过；30 个 events 分区共 378,741 行；7 张 tables；**三个产品均覆盖演示日 2026-06-15 的 96 帧 1344..1439**）
- 发布信息：`results/publish_info.json`

### 目录与规模

| 路径 | 内容 | 文件数 | 约大小 |
|---|---|---:|---:|
| `events/date=YYYY-MM-DD/part-000.parquet` | 30 个日期分区；原始全部列 + `event_id=<文件名>:<1-based行号>`；保留域外明细 | 30 | 18.87 MiB |
| `tables/*.parquet` | 其余 7 张原始表，保留原列 | 7 | 6.60 MiB |
| `predictions/<product>/YYYY-MM-DD.npy` | 06-01~06-29 共 29 天×96 帧；`[96,K,65,71]` float32；**校准后、未平滑**概率 | 87 | 1666.41 MiB |
| `labels/<product>/YYYY-MM-DD.npy` | 同形状 uint8（0/1） | 87 | 416.61 MiB |
| `models/<product>/` | 权重 `model.pt`、校准器 `calibration.joblib`、`calibration.json`、`test_freeze.json`、`config.json`、`test_access_log.json` | 18 | 5.04 MiB |
| `manifest.json` | 每产品每日：`product/date/frame_ids/model_version/calibration/thresholds` | 1 | 0.16 MiB |

产品代码：`h1x24`（K=24）、`h3x8`（K=8）、`near`（K=2）。预测概率值域 `[0,1]`、无 NaN/Inf、无重复帧；阈值逐头一个，产品内各日期一致。已存在同名版本时 `publish_artifacts` 会拒绝覆盖。

## 2. 给 C 的机器可读文件

| 文件 | 用途（PDF 接口） | 说明 |
|---|---|---|
| `artifacts/202606-v1/manifest.json` 及四类目录 | 版本化加载、整版切换 | C 校验维度/日期/重复帧/非有限值/缺文件后原子换版 |
| `results/data_quality.json` | `GET /api/audit/quality` | 字段：`dataset_id, gates[], total_strokes, in_grid, missing_weather_fraction, source_files[{path,sha256,size_bytes}], limitations[]`；G1–G5 全部 pass |
| `results/metrics.json` | `GET /api/models/metrics` | 正式模型 train/val/test 逐头指标；字段对齐 PDF 第 10 页：`product, head, model_version, split, threshold, domain, samples, tp, fp, fn, tn, csi, pod, far, hss, precision, pr_auc, brier, ece, calibration`；顶层含 `data_version / split_counts / split_ranges / domain` |
| `results/experiments.json` | `GET /api/models/experiments` | 16 个 run（3 产品双种子 + near 6 变体双种子）：`run_id, product, seed, variant, changed_variable, split_id, params, train_seconds, inference_ms, metrics[]` |
| `results/model_card.md` | 模型卡展示/审计 | 数据版本、特征、切分、结构、超参、阈值、指标、限制 |
| `results/split.json` | 切分口径 | `train 0..1910 / val 2006..2339 / test 2435..2783 / purged 190` |
| `results/duckdb_query_checks.json` | M2/M1 查询核验 | 按时间/格点/线路/电流视图；含 PDF 第 12 页四组实况示例（全域 3,101 / FDR-05 13 / 当前 15min 2,319 / 全天 12,076）全部 PASS |

口径提醒：
- 实况统计只计 `in_grid=1`（372,914/378,741）；`event_id` 唯一；`max_abs_ka` 逐帧逐格与格点场一致。
- 2 km 格点概率不可表述为塔级定位、跳闸概率或带电作业风险；暴露塔数（≥0.35）只是巡检规模估计。
- 官方线路风险分由 C 统一计算；B 未在产物中写入任何写死的线路风险或示例数字。
- 06-15 在 train 段（仅演示），06-28 在 test 段；不能用 06-15 证明测试效果。

## 3. 正式模型与指标摘要

训练环境：CPU-only PyTorch 2.12.1+cpu；`compact_cpu` 配置（Swin-V2 风格 + 4 专家 top-2 局部 MoE，约 42.4 万参数）；每 run 1 epoch / 956 步（batch=2）。这是受算力约束的真实可复现结果，不等同于 GPU 充分训练上限。

| 产品 | 正式模型版本 | 参数量 | val 宏平均 CSI | test 宏平均 CSI | test POD | test FAR | test HSS | test Brier | test ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `near` | `near-baseline-seed42-compact_cpu` | 423,974 | 0.0463 | 0.2004 | 0.7277 | 0.7803 | 0.3024 | 0.02382 | 0.01319 |
| `h3x8` | `h3x8-baseline-seed42-compact_cpu` | 424,124 | 0.0311 | 0.1059 | 0.3699 | 0.8372 | 0.1380 | 0.04340 | 0.03384 |
| `h1x24` | `h1x24-baseline-seed42-compact_cpu` | 424,524 | 0.0110 | 0.0622 | 0.3477 | 0.8839 | 0.0850 | 0.02057 | 0.01662 |

- 所有头均使用 isotonic（val Brier 低于 Platt，逐头比较）；阈值在 val 校准后概率上按 CSI 最大选择；`test_freeze.json` 之后才读取 test。
- val 的 0–3 h 正样本率约 1.06%，test 约 4.02%，基准率相差约 4 倍；校准器仅在 val 选择，因此 test 上校准后 ECE 反而高于未校准（见 `results/eval_report.md`），报告保留这一真实迁移偏差，不用 test 重选。
- 校准器拟合在 val 上确定性抽取最多 400,000 个样本；val/test 指标用全量帧×格计算。

### 消融与双种子复验（`results/ablation.md`）

| near 变体 | 种子 | test 宏平均 CSI（mean±std） | Brier |
|---|---|---:|---:|
| `baseline`（Swin+MoE） | 42, 2026 | 0.2104 ± 0.0100 | 0.0241 ± 0.0002 |
| `no_moe`（去掉局部 MoE） | 42, 2026 | 0.2027 ± 0.0066 | 0.0239 ± 0.0001 |
| `focal`（BCE→Focal，γ=2，α=0.25） | 42, 2026 | 0.1893 ± 0.0076 | 0.0243 ± 0.0003 |

- `h1x24` 双种子 test CSI：0.0622 / 0.0374；`h3x8` 双种子：0.1059 / 0.1250。
- 差异可能受 CPU 训练预算、随机种子与 val/test 基准率漂移影响；报告未宣称任一改动必然提升，也未在 test 上做事后挑选。
- PPT 第 5 章概率头损失扩展（同主干/同切分/同预算、双种子）：`weighted_bce` test CSI 0.2126±0.0188、`tversky_bce` 0.2264±0.0018、`dice_bce` 0.2106±0.0019（`baseline` 0.2104±0.0100）；详见 `results/ablation.md` 与 `results/ppt5_report.md`。
- PPT 第 5 章次数/强度辅助头（near、双种子、1 epoch、不进入正式 artifacts）：`dfl_gamma` test 次数 NLL 0.1397±0.0003 / 次数 MAE 0.6701±0.0673 / Gamma NLL 17.7571±0.1323 / 强度 MAE 3.7470±0.0627；`nb_gamma` 对应 0.1482±0.0001 / 0.2685±0.0608 / 17.8677±0.0429 / 3.6933±0.0069；**负结果/差异如实报告，不宣称业务提升**。

## 4. B 已交付文件清单

### 代码与测试
- `pipeline/`：`config.py`、`data_prep.py`、`metrics.py`、`model.py`、`m1.py`、`m2.py`、`m3.py`、`utils.py`、`README.md`、`requirements-b.txt`、`sql/duckdb_queries.sql`
- `scripts/`：`00_compute_smoke.py`、`01_data_check.py`、`etl_parquet_duckdb.py`、`02_train_model.py`、`03_train_experiment.py`、`b_publish_and_report.py`
- `tests/test_b_pipeline.py`（11 个 B 侧测试；连同仓库原有测试共 20 个通过）
- `notebooks/01_eda.ipynb`、`notebooks/02_predict_eval.ipynb`（均已实际执行验证）

### 报告与图件
- M1：`results/m1_hash_manifest.json`、`SHA256SUMS.local.txt`、`data_check.json/.md`（**46 项检查全部 PASS**，含 8 个 CSV 字段 schema 与 3 项脱敏策略核验；`data_check.md` 含校验命令、关键输出、问题记录）、`data_audit.md`（含与 PPT/任务书示例口径差异说明）、`label_stats.json`、`granularity_comparison.json`、`split.json`；`figures/eda/` 4 张图
- M2：`results/duckdb_query_checks.json`、`etl_reconciliation.json`、`bigdata_perf.md`、`data_quality.json`、`lineage.md`
- M3：`results/compute_smoke.json`（训练前向/反向/耗时/内存）、`official_runs.json`、`runs/*.json`（16 个 run：3 产品双种子 + near 6 变体双种子）、`metrics.json`、`experiments.json`、`ablation.md`（含双种子均值±标准差与 [min,max] 波动范围及 PPT 第 5 章损失对照）、`eval_report.md`（含真实混淆矩阵手算 POD/FAR/CSI/HSS 核对 PASS）、`model_card.md`（含优化器/训练配置/三段指标/限制/PPT 第 5 章扩展覆盖）；`figures/calibration/` 3 张可靠性图、`figures/ablation/near_ablation_summary.png`
- PPT 第 5 章覆盖（可选扩展，不改变正式发布与 C 的契约）：`pipeline/losses.py`、`pipeline/ppt5.py`、`pipeline/ppt5_aux.py`、`scripts/04_ppt5_verify.py`、`scripts/05_train_ppt5_aux.py`、`results/ppt5_coverage.json`、`results/ppt5_report.md`、`results/ppt5_count_intensity.json/.md`、`results/ppt5_dfl_bins.json`、`results/ppt5_runs/*.json`（4 个辅助头 run）；Notebook `notebooks/01_eda.ipynb`、`02_predict_eval.ipynb` 已执行并保存输出。
- 发布：`results/artifact_validation_202606-v1.json`、`results/publish_info.json`

## 5. 仍待 A / C 交接后由 B 汇总的 M2 内容（未填造）

| 交接物 | 负责人 | B 读取位置 | 当前状态 |
|---|---|---|---|
| 四引擎性能对比（4 线程×3 次中位数）、10×/50× 压测 | C | `results/handoff_c_perf.json`（或 `c_perf_benchmark.json`） | 待接入；`bigdata_perf.md` 第 3 节明确标注 |
| 06-15 566 个有事件分钟 / 96 窗口微批 + 迟到事件 | A | `results/handoff_a_microbatch.json`（或 `a_microbatch_check.json`） | 待接入；`bigdata_perf.md` 第 4 节明确标注 |

A 或 C 将结果放到上述路径后，B 运行：

```powershell
python scripts/b_publish_and_report.py --skip-publish --version 202606-v1
```

即可自动并入 `results/bigdata_perf.md`、`results/data_quality.json` 与 `results/lineage.md`，无需改代码。

## 6. 一键复现命令

```powershell
python scripts/00_compute_smoke.py --device auto --batch-size 1 --threads 8
python scripts/01_data_check.py
python scripts/etl_parquet_duckdb.py --publish-version 202606-v1
python scripts/02_train_model.py --steps 956 --batch-size 2 --lr 1e-3 --seeds 42 --device auto --threads 8
python scripts/03_train_experiment.py --steps 956 --batch-size 2 --lr 1e-3 --seeds 42 2026 --device auto --threads 8
python scripts/b_publish_and_report.py --version 202606-v1
python scripts/04_ppt5_verify.py
python scripts/05_train_ppt5_aux.py --steps 956 --batch-size 2 --lr 1e-3 --seeds 42 2026 --device auto --threads 8
python scripts/04_ppt5_verify.py
python -m pytest tests -q
```

> `artifacts/202606-v1/`、`data/processed/`、`data/warehouse/` 均已 gitignore；原始 CSV 未复制进仓库、未上传。

---

## 完整 swin_m GPU 版本（202606-v2，2027-01-01）

- 新模型：4 阶段 Swin-V2 + 3 个局部 MoE block，约 7,155 万参数；输入为 2 km × 24 帧 × 27 个因果通道（原 24 特征 + 3 个只依赖 t-1 及更早帧的新特征）；详见 `docs/swin_m_design.md`。
- 新发布：`artifacts/202606-v2/`（不覆盖 `artifacts/202606-v1/`）；C 侧审计与报告在 `results/releases/202606-v2/`，包含 `metrics.json`（102 条指标）、`experiments.json`（16 组实验）、`split.json`、`data_quality.json`、模型卡/评估/消融/PPT5/Transformer/辅助头报告与 `HANDOFF.md`。
- 训练：RTX 4060 Laptop 8GB，CUDA PyTorch 2.12.1+cu130，bf16 AMP，batch 24（显存约 5.1GB，实测见 `compute_smoke_swin_m.json`）；8 epoch 预算，val 早停 patience=3；三产品各 2 种子、near 5 个消融各 2 种子、DFL/NB+Gamma 辅助头各 2 种子、2 层 4 头因果 Transformer 2 种子，全部完成。
- C 切换：`$env:THUNDER_ARTIFACTS_DIR="artifacts"; $env:LIGHTNING_RELEASE="202606-v2"`；绑定审计 `python -m server.release bind-audit --version 202606-v2 --source results/releases/202606-v2`。已实测 `server.release check --require-predictions` 返回 `status=ready`，`getMetrics`/`listExperiments` 可读；回退仍可设 `LIGHTNING_RELEASE="202606-v1"`。
- 边界：PPT 的 1 km × 27 通道是参考项目输入口径；课程数据只有 2 km，本版为 2 km × 24 帧 × 27 因果通道，未伪造 1 km。辅助头与 Transformer 不进入 artifacts。
- 旧 `202606-v1` 文件与指标未改动；完整 v1 归档在 `results/releases/202606-v1/` 与 `figures/releases/202606-v1/`。
- 根目录 `results/`、`figures/` 已按任务书交付路径对齐为 v2，`notebooks/02_predict_eval.ipynb` 已更新为读取 v2 并执行；说明见 `results/README.md`。
