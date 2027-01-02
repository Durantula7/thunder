# `scripts/` 可执行脚本索引（以 PDF 三人分工为准）

> 本表按《雷电风险预测与智能研判_三人开发指南》更新：A=前端与回放；B=数据与模型（M1 / M2 汇总 / M3）；C=后端、线路风险与智能体（M4 线路计算 / M6 / 集成）。
> 旧的“A=M1+M4、B=M2+M5、C=M3+M6”分工已废弃；未在本表列出的 A/C 脚本仍由各自负责人按 PDF 落地。

| 脚本路径 | 对应模块 | 负责人 | 状态 | 职责说明 |
|---|---|---|---|---|
| `scripts/00_compute_smoke.py` | M3 训练门禁 | **B** | 已实现 | 训练前测前向/反向耗时与内存/显存，写 `results/compute_smoke.json` |
| `scripts/01_data_check.py` | M1 | **B** | 已实现 | 8 个 CSV 哈希/字段/规模校验、格点场重建、数据审计、4 张 EDA 图、5/15/30 min 对比 |
| `scripts/etl_parquet_duckdb.py` | M2 | **B** | 已实现 | 30 个日期分区 + 7 表 Parquet、DuckDB 视图、逐帧逐格对账、质量门/血缘；汇总 A/C 交接 |
| `scripts/c_m2_benchmark.py` | M2 性能与放大压测 | C | 已实现 | 四引擎（pandas CSV.gz / pandas Parquet / DuckDB / Polars，4 线程×3 次中位数）与 10×/50× 隔离沙箱压测对账，写 `results/handoff_c_perf.json` 并刷新 M2 汇总报告 |
| `scripts/02_train_model.py` | M3 | **B** | 已实现 | 三产品 official 基线（Swin-V2 风格 + 局部 MoE）训练、val 校准/阈值、冻结 test、全量推理与发布 |
| `scripts/03_train_experiment.py` | M3 | **B** | 已实现 | `near` 去 MoE / Focal / 加权 BCE / Tversky+BCE / Dice+BCE 单变量对照、双种子复验（`--variants` 可筛选），更新消融报告/指标/图件；`h1x24`/`h3x8` 双种子复验 |
| `scripts/04_ppt5_verify.py` | M3（PPT 第 5 章） | **B** | 已实现 | 核验 2 层 4 头 Transformer 因果掩码、Swin/MoE、BCE/加权BCE/Focal/Dice/Tversky/Brier/DFL/NB/Gamma 数值性质；写 `results/ppt5_coverage.json` 与 `results/ppt5_report.md` |
| `scripts/05_train_ppt5_aux.py` | M3（PPT 第 5 章 P37–P38） | **B** | 已实现 | 重建 near 次数/强度目标，训练 `dfl_gamma` vs `nb_gamma` 辅助头双种子对照；写 `results/ppt5_count_intensity.md/.json`、`results/ppt5_dfl_bins.json`、`results/ppt5_runs/` |
| `scripts/b_publish_and_report.py` | M1–M3 | **B** | 已实现 | 校验 official runs，生成 M3 报告，原子发布 `artifacts/<version>/`，刷新 M2 汇总报告与 `ppt5_report.md` |
| `scripts/04_line_risk.py` | M4 线路计算 | C | 已实现 | 线路排行、敏感性与红橙命中诊断，缺正式预测时保护已有报告 |
| `scripts/agent_tools.py` | M6 | C | 已实现 | 7 个受控工具，接收请求绑定的查询对象 |
| `scripts/lightning_agent.py` | M6 | C | 已实现 | LangGraph 主子图、单句或连续对话、模型探测和评测入口 |
| `scripts/06_eval_m6_agent.py` | M6 | C | 已实现 | 运行隔离评测，记录来源、轨迹和未验证项 |
| `scripts/export_openapi.py` | 1.1.0 | C | 已实现 | 从正式应用导出接口契约 |
| `scripts/06_train_swin_m.py` | M3（完整 swin_m / v2） | **B** | 已实现 | GPU 训练完整 4 阶段 27 通道 swin_m：official/all/aux/transformer smoke；支持断点续跑与 run 日志 |
| `scripts/07_publish_swin_m.py` | M3（v2 发布） | **B** | 已实现 | 生成 `results/releases/202606-v2/` 报告并发布 `artifacts/202606-v2/`，不覆盖 v1 |
| `scripts/08_swin_m_compute_smoke.py` | M3（GPU 门禁） | **B** | 已实现 | 实测完整 swin_m 在 4060 8GB 的前向/反向/显存/耗时，写 `compute_smoke_swin_m.json` |

C 侧命令、依赖和数据开关见[部署说明](../deploy/README.md)。

```powershell
# B 一键复现
python scripts/00_compute_smoke.py
python scripts/01_data_check.py
python scripts/etl_parquet_duckdb.py
python scripts/02_train_model.py
python scripts/03_train_experiment.py
python scripts/b_publish_and_report.py --version 202606-v1
python scripts/04_ppt5_verify.py
python scripts/05_train_ppt5_aux.py --steps 956 --seeds 42 2026
python scripts/04_ppt5_verify.py
```
