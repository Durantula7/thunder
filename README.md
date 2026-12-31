# 某地区 10 kV 配电网雷电风险预测与雷电智能体综合项目

> 对外统一表述：**某地区电网 10 kV 线路脱敏样本（2026）**。严禁上传原始 CSV 数据包至公网平台或叠加真实地图底图。

## 分工（以《雷电风险预测与智能研判_三人开发指南》PDF 为准）

| 成员 | 负责内容 | 主要目录 / 入口 |
|---|---|---|
| **A** | 前端与回放：实时/历史/预测三屏、问答界面、离线快照、SSE 回放、M2 微批验证 | `dashboard/`、`realtime/` |
| **B** | 数据与模型：M1 校验/EDA、M2 汇总、M3 特征/训练/校准/消融/发布 | `pipeline/`、`scripts/`（B 入口）、`notebooks/`、`figures/`、`results/`、`artifacts/<version>/` |
| **C** | 后端与智能体：M4 线路风险计算、M6 工具与 LangGraph、M2 四引擎/10×/50× 压测、统一部署集成 | `server/`、`backend/`、`src/thunder/` |

> 旧版说明中的“A=M1+M4、B=M2+M5、C=M3+M6+公共底座”以及 `docs/COLLABORATION_GUIDE.md`、`docs/contracts/API_AND_DATA_CONTRACTS.md` 中的旧接口/旧分工属于初始底座遗留，**以 PDF 三人开发指南和后续 C 的接口 1.1.0 落地为准**。

## B 已实现（`feat/b-data-models`）

- M1：8 个 CSV schema/哈希/字段/外键/脱敏策略校验（**46 项全部 PASS**，含 3 项脱敏检查）、15 min 格点场重建、数据审计、4 张 EDA 图、5/15/30 分钟对比；`data_check.md` 含校验命令与问题记录，`data_audit.md` 含与 PPT/任务书示例口径的差异说明；
- M2 汇总：30 个日期分区 + 7 张表 Parquet、DuckDB 视图（时间/格点/线路/电流）、逐帧逐格对账全部一致、PDF 第 12 页示例查询核验、G1–G5 质量门与血缘；A/C 交接待接入处如实标注；
- M3：`h1x24 / h3x8 / near` 标签与切分 `1911/334/349`、24 帧×24 通道严格因果特征、Swin-V2 风格 + 4 专家 top-2 局部 MoE、Platt/isotonic 校准、val 逐头 CSI 阈值、冻结后 test、`near` 去 MoE / Focal / 加权 BCE / Tversky+BCE / Dice+BCE 双种子对照、模型卡、校准图、`artifacts/202606-v1/` 原子发布与校验；
- **PPT 第 5 章覆盖（B / M3 可选扩展，老师要求）**：`pipeline/ppt5.py` 实现并核验 2 层 4 头 Transformer 因果编码器（行和为 1、未来权重为 0）与 Swin/MoE 形状/门控/反传；`pipeline/losses.py` 实现 BCE / 加权 BCE / Focal / Dice / Tversky / Brier 分解 / 33 箱 DFL / NB / Gamma 与 n≥2 平滑 L1；`results/ppt5_report.md` 汇总结构核验、概率头损失对照和 `near` 次数/强度辅助头（`dfl_gamma` vs `nb_gamma`，双种子）真实训练结果。扩展不改变正式发布 `artifacts/202606-v1/` 的 Swin+MoE 概率模型。

B 的详细说明、命令、产物与交接见 [`pipeline/README.md`](pipeline/README.md) 与 [`results/B_HANDOFF.md`](results/B_HANDOFF.md)。

```powershell
# B 侧完整复现（仓库根目录；原始 CSV 通过 THUNDER_RAW_DATA_DIR 或默认相邻目录定位）
python scripts/00_compute_smoke.py
python scripts/01_data_check.py
python scripts/etl_parquet_duckdb.py --publish-version 202606-v1
python scripts/02_train_model.py
python scripts/03_train_experiment.py
python scripts/b_publish_and_report.py --version 202606-v1
python scripts/04_ppt5_verify.py
python scripts/05_train_ppt5_aux.py --steps 956 --seeds 42 2026
python scripts/04_ppt5_verify.py
python -m pytest tests -q
```

> 新增/更新报告：`results/ppt5_report.md`、`results/ppt5_coverage.json`、`results/ppt5_count_intensity.md/.json`、`results/ppt5_dfl_bins.json`；两个 Notebook 已执行并保存输出。

## 旧底座 / Mock 联调（仍可用于回归，不代表 PDF 最终接口）

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
Copy-Item .env.example .env
pytest -v
uvicorn backend.app:app --reload --host 127.0.0.1 --port 8000
```

启动后访问占位页 `http://127.0.0.1:8000/` 与 Swagger UI `http://127.0.0.1:8000/docs`。该 FastAPI 网关目前仍为旧底座 Mock；C 将按 PDF 提供 `server/main.py`、接口 1.1.0、A 的 replay router 与静态大屏挂载。

## 文档

- [pipeline/README.md](pipeline/README.md) — B 流水线实现、口径、命令、产物与限制
- [results/B_HANDOFF.md](results/B_HANDOFF.md) — B → C/A 交接摘要、指标、待接入项
- [scripts/README.md](scripts/README.md) — 脚本索引（按 PDF 更新 B 脚本与 C 线路/A 界面归属）
- [docs/COLLABORATION_GUIDE.md](docs/COLLABORATION_GUIDE.md) — 初始协作底座（旧分工，需按 PDF 同步）
- [docs/contracts/API_AND_DATA_CONTRACTS.md](docs/contracts/API_AND_DATA_CONTRACTS.md) — 旧版 0.1 Mock 契约（C 按 PDF 1.1.0 替换）
