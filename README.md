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

- M1：8 个 CSV schema/哈希/字段/外键校验（43 项全部 PASS）、15 min 格点场重建、数据审计、4 张 EDA 图、5/15/30 分钟对比；
- M2 汇总：30 个日期分区 + 7 张表 Parquet、DuckDB 视图（时间/格点/线路/电流）、逐帧逐格对账全部一致、PDF 第 12 页示例查询核验、G1–G5 质量门与血缘；A/C 交接待接入处如实标注；
- M3：`h1x24 / h3x8 / near` 标签与切分 `1911/334/349`、24 帧×24 通道严格因果特征、Swin-V2 风格 + 4 专家 top-2 局部 MoE、Platt/isotonic 校准、val 逐头 CSI 阈值、冻结后 test、`near` 去 MoE / Focal 消融与双种子复验、模型卡、校准图、`artifacts/202606-v1/` 原子发布与校验。

B 的详细说明、命令、产物与交接见 [`pipeline/README.md`](pipeline/README.md) 与 [`results/B_HANDOFF.md`](results/B_HANDOFF.md)。

```powershell
# B 侧完整复现（仓库根目录；原始 CSV 通过 THUNDER_RAW_DATA_DIR 或默认相邻目录定位）
python scripts/00_compute_smoke.py
python scripts/01_data_check.py
python scripts/etl_parquet_duckdb.py --publish-version 202606-v1
python scripts/02_train_model.py
python scripts/03_train_experiment.py
python scripts/b_publish_and_report.py --version 202606-v1
python -m pytest tests -q
```

## Docker 一键运行（`setup.bat` + `start.bat`）

**本项目不使用 MySQL / PostgreSQL / Redis 等独立数据库**；数据存于 Parquet 文件、嵌入式 DuckDB 文件数据库（`thunder_data` 卷）与 `.npy/.npz/JSON` 产物（`thunder_artifacts` 卷）。详见 [docs/DOCKER.md](docs/DOCKER.md)。

```bat
:: 1. 首次：构建镜像 + 把原始 CSV 导入 Docker 卷（可加 --train 在容器内完整训练并发布）
setup.bat --data-dir "C:\path\to\02_原始数据"

:: 2. 启动/停止前后端容器
start.bat                 :: 启动后端 + 前端（默认 http://127.0.0.1:8080 / http://127.0.0.1:8000）
start.bat backend         :: 只启动后端
start.bat frontend        :: 启动前端（含依赖 backend）
start.bat stop            :: 停止前后端容器（保留数据卷）
start.bat stop frontend   :: 只停止前端
start.bat restart backend :: 重启后端
start.bat status          :: 查看状态
start.bat logs backend    :: 查看日志
start.bat down            :: 删除容器（保留数据卷）
start.bat reset --yes     :: 删除容器与数据卷（危险）
```

> 当前仓库只有旧 Mock 后端与占位页，容器已支持自动切换：C 合入 `server/main.py` 后 `start.bat restart backend` 自动改用 `server.main:app`；A 将静态页放入 `dashboard/` 后 `start.bat restart frontend` 即可。首次构建镜像需几分钟，需先启动 Docker Desktop。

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

- [docs/DOCKER.md](docs/DOCKER.md) — Docker 容器、数据库说明、`setup.bat` / `start.bat` 用法与排错
- [pipeline/README.md](pipeline/README.md) — B 流水线实现、口径、命令、产物与限制
- [results/B_HANDOFF.md](results/B_HANDOFF.md) — B → C/A 交接摘要、指标、待接入项
- [scripts/README.md](scripts/README.md) — 脚本索引（按 PDF 更新 B 脚本与 C 线路/A 界面归属）
- [docs/COLLABORATION_GUIDE.md](docs/COLLABORATION_GUIDE.md) — 初始协作底座（旧分工，需按 PDF 同步）
- [docs/contracts/API_AND_DATA_CONTRACTS.md](docs/contracts/API_AND_DATA_CONTRACTS.md) — 旧版 0.1 Mock 契约（C 按 PDF 1.1.0 替换）
