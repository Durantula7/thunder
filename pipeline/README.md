# B 流水线：数据工程、模型训练与评估（M1 / M2 汇总 / M3）

本目录是 B 的独占代码区，按《雷电风险预测与智能研判_三人开发指南》实现：

- **M1**：8 个原始 CSV 校验（含脱敏策略检查，46/46 PASS）、自建本地哈希、15 min 格点场重建、数据审计（含 PPT/任务书口径差异说明）、EDA、5/15/30 min 对比；
- **M2 汇总**：30 个日期分区 + 7 张表 Parquet、DuckDB 视图、逐帧逐格对账、质量门与血缘、性能/微批交接汇总；
- **M3**：三条产品线标签、严格因果特征、Swin-V2 风格 + 局部 MoE 模型、校准/阈值/冻结测试、`near` 损失单变量对照（BCE / 去 MoE / Focal / 加权 BCE / Tversky+BCE / Dice+BCE，双种子）、版本化产物发布；
- **PPT 第 5 章覆盖（可选扩展）**：`ppt5.py`（2 层 4 头 Transformer 因果掩码核验、Swin/MoE 结构核验、`results/ppt5_report.md`）、`losses.py`（BCE/加权 BCE/Focal/Dice/Tversky/Brier 分解/33 箱 DFL/NB/Gamma）、`ppt5_aux.py`（`near` 次数/强度辅助头 `dfl_gamma` vs `nb_gamma` 双种子训练对照，不写入正式发布）。

> 分工硬边界：B 不改 A 的 `dashboard/`、`realtime/`，不改 C 的 `server/`、`backend/`；B 只写 `pipeline/`、`scripts/`（B 入口）、`notebooks/`、`figures/`、`results/`、`artifacts/<version>/` 和工作缓存 `data/`。

## 1. 环境

```powershell
# 仓库根目录
python -m pip install duckdb polars pyarrow
# 其余基础依赖：numpy pandas scipy scikit-learn matplotlib joblib torch
# 本机实测：Python 3.13.3 / PyTorch 2.12.1+cpu / DuckDB 2.0.1 / Polars 2.2.0 / PyArrow 27.0.0
```

原始 CSV 不在仓库里，默认自动寻找：

1. 环境变量 `THUNDER_RAW_DATA_DIR`；
2. `thunder/data/raw/`；
3. `thunder/../能源信息系统设计综合实践/02_原始数据/`（本机实际位置）。

可用环境变量：`THUNDER_DATA_DIR`（工作缓存，默认 `data/`）、`THUNDER_ARTIFACTS_DIR`（默认 `artifacts/`）、`B_RELEASE_VERSION`（默认 `202606-v1`）、`TRAIN_DEVICE`（`auto/cpu/cuda`；`auto` 在 CUDA 可用时选 `cuda`，否则 `cpu`）。PDF 起始训练配置为 `TRAIN_DEVICE=auto / BATCH_SIZE=1 / NUM_WORKERS=0 / PRECISION=fp32`；本机 CPU-only 经 `00_compute_smoke.py` 实测后正式实验按机器调整为 `batch=2`，其余不变，记录见 `results/compute_smoke.json` 与 `results/model_card.md`。

## 2. 一键命令

```powershell
python scripts/00_compute_smoke.py               # 训练前算力门禁：前向/反向/耗时/内存 -> results/compute_smoke.json
python scripts/01_data_check.py                  # M1 校验 + EDA + 审计报告
python scripts/etl_parquet_duckdb.py --publish-version 202606-v1   # M2 Parquet/DuckDB + 逐格对账 + PDF 示例查询核验 + 报告
python scripts/02_train_model.py                 # 三产品 official 基线（seed=42，1 epoch=956 步，batch=2）
python scripts/03_train_experiment.py            # near no_moe/focal/weighted_bce/tversky_bce/dice_bce 消融 + 双种子复验
python scripts/b_publish_and_report.py --version 202606-v1   # 写报告 + 发布 artifacts + 刷新 M2 汇总
python scripts/04_ppt5_verify.py                 # PPT 第 5 章结构/损失数值核验 -> ppt5_coverage.json + ppt5_report.md
python scripts/05_train_ppt5_aux.py --steps 956 --seeds 42 2026   # DFL vs NB + Gamma 次数/强度辅助头双种子对照
python scripts/04_ppt5_verify.py                 # 汇总最新报告
```

`scripts/03_train_experiment.py` 支持 `--variants weighted_bce tversky_bce dice_bce` 只跑指定单变量变体；`scripts/05_train_ppt5_aux.py` 支持 `--variants dfl_gamma|nb_gamma` 与 `--summary-only`。

`scripts/02_train_model.py` 可加 `--publish` 在训练完 official 后立即发布；`--force` 重训；`--steps` 改训练预算；`--batch-size`、`--device` 改训练配置；`--threads` 控制 CPU 线程数。`run_compute_smoke()` 与脚本已把前向/反向耗时、显存（CPU 下为进程 RSS）、`torch` 版本与 CUDA 可用性写入 `results/compute_smoke.json`。

## 3. 数据口径

- 网格：65×71=4,615 格，2 km；`cell_id = row*71 + col`；`row` 自南向北。
- 时间：2026-06-01 00:00 ~ 2026-06-30 23:45，15 min 一帧，共 2,880 帧；起报帧 `t=0..2783`。
- 切分（PDF 暂定，详见 `results/split.json`）：
  - train `0..1910`（1,911 帧）；val `2006..2339`（334 帧）；test `2435..2783`（349 帧）；
  - 跨边界缓冲区 `1911..2005`、`2340..2434` 不参与训练/验证/测试指标；
  - 前 24 帧历史不足用有效历史掩码。
- 产品代码（头号从 0 开始）：
  - `h1x24`：K=24，头 h 覆盖 `[t+4h, t+4h+4)`；
  - `h3x8`：K=8，头 h 覆盖 `[t+12h, t+12h+12)`；
  - `near`：K=2，头 0 为 `[t,t+4)`，头 1 为 `[t,t+12)`。
- 标签：窗口内该格 `in_grid=1` 落雷次数 >0。测试验证 `near h0 == h1x24 h0`、`near h1 == h3x8 h0`。

## 4. 特征（24 帧 × 24 通道）

- 动态 5 通道（每个历史时刻 f ∈ [t-24, t-1]）：
  1. `log1p(count_15m(f))`
  2. `max_abs_ka(f) / 100`
  3. `log1p(roll_1h(f))`、`log1p(roll_3h(f))`、`log1p(roll_6h(f))`（截至 f 的滚动累计）
- 原点静态 19 通道（广播到 24 帧，全部来自 t-1 及更早）：
  3×3 / 5×5 邻域 1 h 累计、全域活跃格比例、10 km 半径 5 格圆盘 1 h 累计、历史有效比例；
  气象五要素 `precip/temp/rh/press/ws`（t 之前最近完整整点小时；训练段中位数填充 + 训练段均值/标准差标准化）；
  五个缺测标识、观测覆盖掩膜（陆地代理，已注明局限）、归一化行/列、归一化中心距。

泄漏测试：`tests/test_b_pipeline.py::test_features_do_not_use_future_frames` 修改 `t` 及之后所有帧，验证 t 时刻输入逐位不变。

## 5. 模型（compact_cpu，CPU 可复现）

- 输入 `[B, 24, 24, 65, 71]`，右侧/下侧补零到 72×72；
- 3D 卷积时空嵌入（kernel=stride=4）→ 18×18 / 48 通道；
- Swin-V2 风格两阶段主干：pre-LN、余弦注意力、相对位置偏置、4 头/4 头、窗口 6/3、每阶段 2 个 block（W-MSA + 带 mask 的 SW-MSA）、patch merging；
- 局部 MoE：阶段 1/2 各最后一个 block 的 FFN 替换为 4 专家 top-2；门控 top-2 权重归一；先算全部专家再 gather；负载均衡损失 `E·Σ f_i P_i` 以 0.01 加入总损失；
- 解码：阶段 1 跳连融合 + 转置卷积上采样回 72×72，与末帧 6 通道快捷特征相加，裁剪回 65×71，1×1 卷积输出 K 个 logits；
- 三产品分别初始化、训练、保存、校准、选阈值，不共享主干。无外部预训练权重。

`standard_gpu_config()` 提供同接口的更大配置（stem stride 2、embed_dim 64、mlp_ratio 4），但当前 CPU-only 环境未使用；任何配置差异均在模型卡披露。

### PPT 第 5 章覆盖（可选扩展，`pipeline/ppt5.py`、`losses.py`、`ppt5_aux.py`）

- **Transformer（P22–P26）**：2 层 4 头 pre-LN 编码器（d=128、d_k=32、FFN 4d=512），72×72 → 8×8 patch → 81 token/帧（T=24 时 1,944 token）；因果掩码核验行和误差 ~2e-7、未来位置权重严格 0。作为结构与数值核验模块，不替换正式 Swin+MoE 主干。
- **Swin / MoE（P27–P31）**：核验窗口划分/循环移位还原/mask、patch merging 形状链 16×16×96 → 8×8×192 → 4×4×384 → 2×2×768；4 专家 top-2 门控归一、aux 公式与反传。
- **损失（P32–P38）**：`losses.py` 实现稳定 BCE、加权 BCE、Focal、Dice、Tversky、Tversky+加权 BCE（α=0.82，β=0.18，pos_weight=5）、BCE+0.5×Dice、Brier Murphy 分解、33 箱 DFL、NB(mu, alpha)、Gamma(mu_I, k)+n≥2 平滑 L1，全部数值核验见 `results/ppt5_coverage.json`。
- **概率头单变量损失对照（near，双种子）**：`weighted_bce`、`tversky_bce`、`dice_bce` 与既有 `baseline`、`no_moe`、`focal` 同主干/同切分/同预算，结果在 `results/ablation.md` 与 `results/ppt5_report.md`。
- **次数/强度辅助头（P37–P38）**：由原始 CSV 重建每帧每格 `sum|I|`、`sum log|I|`，对 `near` 两个窗口统计次数 n、mean|I|、meanlog|I|；`SwinMoE2km.forward_with_aux` 增加可选辅助头（`aux_task=dfl_gamma|nb_gamma`），同一主干/同预算、双种子，只改变次数头 DFL vs NB；结果在 `results/ppt5_count_intensity.md/.json`、`results/ppt5_dfl_bins.json`、`results/ppt5_runs/`。辅助头不写入正式 artifacts。

## 6. 校准、阈值与冻结测试

1. 仅在 val 上逐头比较 Platt 与保序回归，按 val Brier（再 ECE、方法名）选择校准器；每个校准器最多在 400,000 个 val 样本上拟合（确定性抽样），val 指标用全量 val 计算；
2. 在选中的校准后 val 概率上精确扫描所有唯一阈值，取 CSI 最大；并列规则：CSI 降序 → HSS 降序 → |阈值-0.5| 升序 → 阈值升序；
3. 写 `test_freeze.json` 后才读取 test 标签/概率；
4. 写 `test_access_log.json` 留痕。

指标：POD、FAR、CSI、HSS、精确率、PR-AUC、Brier、ECE（15 等宽分箱）+ 可靠性图；逐头记录并给宏平均。主评测域 `all_4615`。

## 7. 产物

### 工作缓存（已 gitignore）
- `data/warehouse/thunder.duckdb`（schema `b_warehouse`）：`events`、`events_query`、`events_current`、`events_by_line`（走廊唯一格）、`events_by_cell`、`events_by_frame` 及 7 张表视图；查询模板见 `pipeline/sql/duckdb_queries.sql`，PDF 第 12 页示例核验见 `results/duckdb_query_checks.json`；
- `data/processed/lightning_grid_15min.npz`：counts `(2880,65,71)` int32，总和 372,914；max_abs_ka `(2880,65,71)` float32；frame_times；
- `data/processed/labels/<product>.npy`：`(2784,K,65,71)` uint8；
- `data/processed/weather_fields.npz` + `weather_stats.json`：720×5×65×71 标准化气象、缺测掩膜、覆盖掩膜、训练段统计量；
- `data/processed/runs/<run_id>/`：`model.pt`、`calibration.joblib`、`test_freeze.json`、`raw_probs.npy`（official，约 1.66 GiB 全量）；
- `data/warehouse/thunder.duckdb`：DuckDB 视图库（工作用）。

### 发布 `artifacts/<version>/`（B 写、C 只读；gitignore）
```text
artifacts/<version>/
├─ events/date=YYYY-MM-DD/part-000.parquet   # 30 分区，全部原始列 + event_id=文件名:行号
├─ tables/<name>.parquet                     # 其余 7 表
├─ predictions/<product>/YYYY-MM-DD.npy      # 29 天 × 96 帧，[96,K,65,71] float32 校准后未平滑概率
├─ labels/<product>/YYYY-MM-DD.npy           # [96,K,65,71] uint8
└─ manifest.json                             # schema=v1, version, shape=[65,71], products[87 项]
```

`manifest.json` 每个产品每日一项：`product,date,frame_ids,model_version,calibration,thresholds`。`publish_artifacts` 先写 `.staging/<version>/`，完整性校验通过后原子改名；已存在同名版本时拒绝覆盖。

### 报告与图件（纳入 git）
- `results/`：`split.json`、`m1_hash_manifest.json`、`SHA256SUMS.local.txt`、`data_check.json/.md`、`data_audit.md`、`label_stats.json`、`granularity_comparison.json`、`duckdb_query_checks.json`、`etl_reconciliation.json`、`compute_smoke.json`、`bigdata_perf.md`、`data_quality.json`、`lineage.md`、`official_runs.json`、`runs/*.json`（16 个：三产品双种子 + near 去 MoE/Focal/加权BCE/Tversky+BCE/Dice+BCE 双种子）、`metrics.json`、`experiments.json`、`ablation.md`、`eval_report.md`、`model_card.md`、`publish_info.json`、`artifact_validation_<version>.json`、`B_HANDOFF.md`、`ppt5_report.md`、`ppt5_coverage.json`、`ppt5_count_intensity.json/.md`、`ppt5_dfl_bins.json`、`ppt5_runs/*.json`（4 个辅助头 run）；
- `figures/`：`eda/*.png`（4 张）、`calibration/<product>_reliability.png`、`ablation/near_ablation_summary.png`（含 6 个 near 变体）。
- 工作缓存（gitignore）：`data/processed/ppt5_intensity_grids.npz`（每帧每格 `sum|I|`、`sum log|I|`）、`data/processed/ppt5_runs/<run_id>/`（辅助头模型权重）。

## 8. 当前 CPU 限制与如实披露

- 本机 PyTorch 为 `2.12.1+cpu`（无 CUDA）；正式结果使用 `compact_cpu` 配置、每 run 1 epoch / 956 步（batch=2），单 run 训练约 1~1.5 分钟，参数量约 42.4 万。它实现了 PDF 要求的 Swin 窗口/移位/mask、patch merging、4 专家 top-2 局部 MoE、辅助损失反传与解码回网格，但规模小于技术讲解 PPT 的参考主干。
- 2,784 帧全量概率在 `h1x24` 上约 1.15 GiB（float32）；训练与评估全程使用 memmap/逐日写出，避免整包载入前端或内存。
- val 的 0–3 h 正样本率约 1.06%，test 约 4.02%，阈值直接迁移会造成空报/漏报结构变化；校准器只按 val 选择，因此 test 上 ECE 可能反而高于未校准，报告保留该真实结果。
- 2 km 格点不可表述为塔级定位、跳闸概率或带电作业风险；23 条故障不能推断年故障率。
- PPT 第 5 章扩展：Transformer 为结构/因果掩码核验模块，未接入正式主干；DFL/NB/Gamma 辅助头仅用于可选扩展研究（`near`、2 种子、1 epoch），结果中 DFL 的 test 次数 NLL 略低但次数 MAE 高于 NB、Gamma 强度 NLL 高且两者接近；均未进入正式发布，不宣称超出正式基线的业务提升。

## 9. 给 A / C 的交接

- **B → C**：`artifacts/<version>/{events,tables,predictions,labels,manifest.json}` + `results/metrics.json`（字段对齐 PDF 第 10 页 `/api/models/metrics`）+ `results/experiments.json`（`/api/models/experiments`）+ `results/data_quality.json`（`/api/audit/quality`）+ `results/model_card.md`。
- **C → B**：把四引擎性能/10×/50× 压测结果写到 `results/handoff_c_perf.json`（或 `c_perf_benchmark.json`），重跑 `scripts/b_publish_and_report.py --skip-publish` 即并入 `results/bigdata_perf.md`；未提供时报告明确标“待接入”，不填造数字。
- **A → B**：把 06-15 微批/迟到事件记录写到 `results/handoff_a_microbatch.json`（或 `a_microbatch_check.json`），同样自动并入 M2 报告；未提供时明确标“待接入”。
