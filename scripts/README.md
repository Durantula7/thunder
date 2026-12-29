# `scripts/` 任务书可执行脚本目录索引

本目录用于存放各模块按任务书路径约定提交的可运行脚本（内部实现方式完全由负责人自主设计）：

| 脚本路径 | 对应模块 | 负责人 | 职责说明 |
|---|---|---|---|
| `scripts/01_data_check.py` | M1 | A | 8 个原始 CSV 完整性校验、SHA256/manifest 基线、15 min 格点场重建与对账 |
| `scripts/etl_parquet_duckdb.py` | M2 | B | Parquet 分区入仓、查询视图、复算对账、性能对比、10×/50× 压测、微批模拟与质量门 |
| `scripts/02_train_model.py` | M3 | C | 三条产品线（1h×24 / 3h×8 / 1h&3h）标签重建、训练、验证选阈值与校准、导出 `data/predictions/` |
| `scripts/03_train_experiment.py` | M3 | C | 受控单变量消融实验与可选深度学习扩展对照 |
| `scripts/04_line_risk.py` | M4 | A | 线路/杆塔风险聚合（可复用 `thunder.risk_rules`）、敏感性分析、命中率诊断与简报 |
| `scripts/agent_tools.py` | M6 | C | 7 个受控纯 Python 工具封装与 `ToolInputError` 护栏 |
| `scripts/lightning_agent.py` | M6 | C | 雷电智能体编排、规划器、CLI 入口与评测脚本 |
