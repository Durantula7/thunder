# `scripts/` 可执行脚本索引（以 PDF 三人分工为准）

> 本表按《雷电风险预测与智能研判_三人开发指南》更新：A=前端与回放；B=数据与模型（M1 / M2 汇总 / M3）；C=后端、线路风险与智能体（M4 线路计算 / M6 / 集成）。
> 旧的“A=M1+M4、B=M2+M5、C=M3+M6”分工已废弃；未在本表列出的 A/C 脚本仍由各自负责人按 PDF 落地。

| 脚本路径 | 对应模块 | 负责人 | 状态 | 职责说明 |
|---|---|---|---|---|
| `scripts/00_compute_smoke.py` | M3 训练门禁 | **B** | 已实现 | 训练前测前向/反向耗时与内存/显存，写 `results/compute_smoke.json` |
| `scripts/01_data_check.py` | M1 | **B** | 已实现 | 8 个 CSV 哈希/字段/规模校验、格点场重建、数据审计、4 张 EDA 图、5/15/30 min 对比 |
| `scripts/etl_parquet_duckdb.py` | M2 | **B** | 已实现 | 30 个日期分区 + 7 表 Parquet、DuckDB 视图、逐帧逐格对账、质量门/血缘；汇总 A/C 交接 |
| `scripts/02_train_model.py` | M3 | **B** | 已实现 | 三产品 official 基线（Swin-V2 风格 + 局部 MoE）训练、val 校准/阈值、冻结 test、全量推理与发布 |
| `scripts/03_train_experiment.py` | M3 | **B** | 已实现 | `near` 去 MoE / Focal 单变量对照、双种子复验，更新消融报告/指标/图件 |
| `scripts/b_publish_and_report.py` | M1–M3 | **B** | 已实现 | 校验 official runs，生成 M3 报告，原子发布 `artifacts/<version>/`，刷新 M2 汇总报告 |
| `scripts/04_line_risk.py` | M4 线路计算 | C | 待 C 实现 | 官方风险分、逐塔依据、敏感性与红橙命中诊断（A 只负责 M4 界面） |
| `scripts/agent_tools.py` | M6 | C | 待 C 实现 | 7 个受控纯 Python 工具封装与 `ToolInputError` 护栏 |
| `scripts/lightning_agent.py` | M6 | C | 待 C 实现 | LangGraph 主子图、规划器、会话/报告与评测入口 |

```powershell
# B 一键复现
python scripts/00_compute_smoke.py
python scripts/01_data_check.py
python scripts/etl_parquet_duckdb.py
python scripts/02_train_model.py
python scripts/03_train_experiment.py
python scripts/b_publish_and_report.py --version 202606-v1
```
