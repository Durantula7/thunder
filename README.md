# 某地区 10 kV 配电网雷电风险预测与雷电智能体综合项目

> 对外统一表述：**某地区电网 10 kV 线路脱敏样本（2026）**。严禁上传原始 CSV 数据包、预测数组、离线快照、运行库或外部模型密钥至公网平台，严禁叠加真实地图底图；本系统结果仅用于教学与实训演示，不作生产调度依据。

---

## 目录

1. [团队分工与模块边界](#1-团队分工与模块边界)
2. [启动流程全景速览（按场景选入口）](#2-启动流程全景速览按场景选入口)
3. [启动前准备（环境、配置与三级数据模式）](#3-启动前准备环境配置与三级数据模式)
4. [分场景详细启动指南](#4-分场景详细启动指南)
   - [流程一：正式 1.1.0 全栈一体化服务（本地启动，推荐主入口）](#流程一正式-110-全栈一体化服务本地启动推荐主入口)
   - [流程二：Docker Compose 容器化一键启动](#流程二docker-compose-容器化一键启动)
   - [流程三：A 侧前端大屏独立预览、监听构建与离线快照](#流程三a-侧前端大屏独立预览监听构建与离线快照)
   - [流程四：M6 雷电智能体命令行、外部 LLM 探测与线路风险评测](#流程四m6-雷电智能体命令行外部-llm-探测与线路风险评测)
   - [流程五：B 侧离线数据工程与模型训练发布（v1 CPU / v2 GPU）](#流程五b-侧离线数据工程与模型训练发布v1-cpu--v2-gpu)
   - [流程六：旧版 0.1 Mock 对接网关（仅历史回归兼容）](#流程六旧版-01-mock-对接网关仅历史回归兼容)
   - [流程七：自动化测试与端到端（E2E）验证](#流程七自动化测试与端到端e2e验证)
5. [已实现成果摘要（B 侧 M1–M3 & C 侧 1.1.0 / M6）](#5-已实现成果摘要b-侧-m1m3--c-侧-110--m6)
6. [文档索引](#6-文档索引)

---

## 1. 团队分工与模块边界

> 分工以《雷电风险预测与智能研判_三人开发指南》PDF 及 C 侧 1.1.0 正式接口为准。旧版说明中的“A=M1+M4、B=M2+M5、C=M3+M6+公共底座”以及 [`docs/COLLABORATION_GUIDE.md`](docs/COLLABORATION_GUIDE.md)、[`docs/contracts/API_AND_DATA_CONTRACTS.md`](docs/contracts/API_AND_DATA_CONTRACTS.md) 属于初始底座遗留，仅作历史兼容参考。

| 成员 | 负责内容 | 主要目录 / 入口 |
|---|---|---|
| **A** | 前端与回放：实时/历史/预测三屏（2D 热力 / 3D 柱图 / 3D 地形）、问答面板、离线快照、SSE 回放、M2 微批验证 | `dashboard/`、`realtime/` |
| **B** | 数据与模型：M1 校验/EDA、M2 DuckDB/Parquet 数仓汇总、M3 因果特征/Swin+MoE 训练/校准/消融/原子发布 | `pipeline/`、`scripts/`（B 入口）、`notebooks/`、`figures/`、`results/`、`artifacts/<version>/` |
| **C** | 后端与智能体：M4 线路风险计算、M6 受控工具与 LangGraph 主子图、M2 四引擎/10×/50× 压测、1.1.0 统一部署集成 | `server/`、`backend/`、`src/thunder/`、`deploy/` |

---

## 2. 启动流程全景速览（按场景选入口）

仓库根目录已提供 **Windows 一键启停脚本**（[`start.ps1`](start.ps1) / [`start.bat`](start.bat) 与 [`stop.ps1`](stop.ps1) / [`stop.bat`](stop.bat)，均支持在资源管理器直接双击或在终端执行）：

```powershell
.\start.ps1                  # 一键自检并启动正式 1.1.0 全栈服务（http://127.0.0.1:8000/）
.\start.ps1 -BuildFrontend   # 强制重新编译前端大屏后启动
.\start.ps1 -Mode docker     # 使用 Docker Compose 一键容器化启动
.\start.ps1 -Mode preview    # 启动 A 侧 8070 端口独立 CSV 实况预览
.\start.ps1 -Mode check      # 仅执行发布包与实况数据完整性健康核验
.\stop.ps1                   # 一键安全关闭本项目所有本地服务进程与 Docker 容器并释放端口
```

手动执行时，所有命令均需在**本仓库根目录**（含 `pyproject.toml` 的目录）下运行：

| 启动场景 | 入口 / 命令核心 | 默认端口 / 形态 | Python / 前端环境 | 最低数据要求 |
|---|---|---|---|---|
| **① 正式全栈服务（推荐）** | `uvicorn server.main:app --workers 1` | `http://127.0.0.1:8000/`（大屏 + API + 回放 + 智能体同源） | `.venv`（Python 3.11 锁定）+ `dashboard` 构建产物 | `artifacts/<version>/`（完整）或 `data/raw/`（实况回退）或空数据诊断 |
| **② Docker 容器化部署** | `docker compose -f deploy/compose.yaml up -d --build` | `http://127.0.0.1:8000/` | Docker Desktop（镜像内置 Node 22 + Python 3.11） | 只读挂载 `data/raw/`、`artifacts/`、`results/` |
| **③ A 侧前端独立预览** | `python -X utf8 dashboard/serve.py` 或直开 `dashboard/index.html` | `http://127.0.0.1:8070/` 或本地离线文件 | Node 22 + Python 3.10+ | 8 个原始 CSV（或从 8000 服务导出的离线快照） |
| **④ M6 智能体 CLI / 评测** | `scripts/lightning_agent.py` / `06_eval_m6_agent.py` | 命令行单轮/多轮对话或评测产物 | `.venv`（Python 3.11 + `[m6]`） | 同正式服务；默认规则模式免 API Key |
| **⑤ B 侧数据与模型训练** | `scripts/00`~`08`、`etl_parquet_duckdb.py`、`b_publish_and_report.py` | 离线批处理流水线 | 独立 `.venv-b`（CPU）或 `.venv-gpu`（CUDA） | 8 个原始 CSV → 生成 `data/` 与 `artifacts/<version>/` |
| **⑥ 旧版 0.1 Mock 网关** | `uvicorn backend.app:app` | `http://127.0.0.1:8000/docs`（与正式服务端口互斥） | Python 3.10+ | 无需真实数据（**新大屏不兼容此入口**） |

---

## 3. 启动前准备（环境、配置与三级数据模式）

### 3.1 环境隔离设计说明

本项目刻意没有将所有依赖塞入单一 `requirements.txt`，而是将**在线运行环境**与**离线算法训练环境**物理隔离：

* **在线服务与智能体环境（轻量锁定）**：由 [`pyproject.toml`](pyproject.toml) 定义，生产锁文件为 [`deploy/requirements-py311.txt`](deploy/requirements-py311.txt)，开发测试约束文件为 [`deploy/constraints-py311.txt`](deploy/constraints-py311.txt)（目标版本 **Python 3.11**）。在线服务直接读取离线产出的 `.npy` 与 `.parquet`，不携带 PyTorch 等重型训练框架。
* **离线数据工程与深度学习环境（B 侧）**：由 [`pipeline/requirements-b.txt`](pipeline/requirements-b.txt) 独立管理（含 `torch`、`polars`、`pyarrow`、`pandas`、`scikit-learn`、`matplotlib` 等），建议安装在独立的 `.venv-b` 或 `.venv-gpu` 中（已被 `.gitignore` 忽略）。
* **前端构建环境（A 侧）**：需 **Node.js 22** 与 npm，依赖由 [`dashboard/package-lock.json`](dashboard/package-lock.json) 锁定。

> **推荐使用 `uv` 管理多 Python 环境**：即使本机全局安装了其他 Python 版本（如 3.13），`uv` 也可自动拉取隔离的 `CPython 3.11.18` 并按锁文件秒级安装依赖。若尚未安装 `uv`，可在 PowerShell 执行：
> ```powershell
> powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
> ```

### 3.2 创建 `.env` 配置文件

首次拉取仓库后，将 [`.env.example`](.env.example) 复制为 `.env`（`.env` 已被 Git 与 Docker 构建上下文忽略，严禁提交）：

```powershell
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

核心环境变量说明：

| 变量名 | 默认值（`.env.example`） | 说明 |
|---|---|---|
| `THUNDER_RAW_DATA_DIR` | `./data/raw` | 8 个原始脱敏 CSV 所在目录（支持相对仓库根路径或绝对路径） |
| `THUNDER_ARTIFACTS_DIR` | `artifacts` | B 侧发布的版本化模型产物根目录 |
| `LIGHTNING_RELEASE` | `artifacts/202606-v2` | 本地正式服务优先加载的发布版本（回退 CPU 版填 `artifacts/202606-v1`；**注意 Docker Compose 中仅填纯版本号如 `202606-v2`**） |
| `ALLOW_CSV_FALLBACK` | `true` | 缺少 `artifacts/` 发布包时，是否自动回退至 `THUNDER_RAW_DATA_DIR` 下的原始 CSV 提供实况服务（正式预测验收时设为 `false`） |
| `THUNDER_RESULTS_DIR` | `results` | 审计基准与运行期目录（服务仅写入 `results/runtime/`，如 SQLite 会话库 `agent_store.sqlite3`） |
| `PLANNER` | `rule` | M6 智能体规划器：`rule`（默认纯本地规则，零外部调用）或 `llm`（外部大模型，需先通过 `--probe` 探测） |
| `LIGHTNING_AGENT_*` | 空 | 外部大模型三要素：`LIGHTNING_AGENT_BASE_URL`、`LIGHTNING_AGENT_MODEL`、`LIGHTNING_AGENT_API_KEY` |
| `APP_PORT` | `8000` | Docker Compose 宿主机映射端口（或 `dashboard/serve.py` 预览端口覆盖） |

### 3.3 数据与模型发布包准备（支持三级启动态）

所有原始 CSV 与 `artifacts/` 发布包均不进入 Git 仓库。服务启动时会按以下优先级自动判定运行模式：

1. **完整发布包模式（实况 + 预测 + 线路风险 + 智能问答与研判报告全功能）**
   * 将 B 侧产出的版本目录放入 `artifacts/202606-v2/`（GPU 完整 `swin_m` 版）或 `artifacts/202606-v1/`（CPU 紧凑版），包含 `manifest.json`、`events/`、`tables/`、`predictions/`、`labels/`。
   * 确保 `.env` 中 `LIGHTNING_RELEASE` 与实际放入的版本一致。
2. **CSV 实况回退模式（无 `artifacts/` 时自动启用，提供实况回放、历史筛选与实况问答）**
   * 保持 `ALLOW_CSV_FALLBACK=true`，将课程下发的 **8 个原始 CSV** 放入 `data/raw/`（推荐直接放入 `data/raw/`，可同时满足 C 侧后端、B 侧训练脚本与 Docker 默认挂载）：
     `lightning_points_202606.csv`、`weather_1h_2km.csv`、`grid_2km.csv`、`faults.csv`、`lines.csv`、`towers.csv`、`measures_library.csv`、`regulations_index.csv`。
   * 服务启动时会自动对照 [`results/data_quality.json`](results/data_quality.json) 校验 8 个文件的大小与 SHA256 指纹（标准课程包识别版本号为 `csv-4dc987f41c4d`）。该模式不合成虚假预测，预测与预测报告接口会明确返回缺预测状态。
3. **无数据诊断与测试模式（零外部数据即可运行）**
   * 既无 `artifacts/` 也无 CSV 时，服务仍可启动查看 `/docs`、`/api/health`、`/api/meta`（不会自动挂载测试数据）；所有单元与端到端测试会在隔离临时目录自动生成合成数据运行。

---

## 4. 分场景详细启动指南

### 流程一：正式 1.1.0 全栈一体化服务（本地启动，推荐主入口）

正式服务入口为 `server.main:app`，由单进程 Uvicorn 同源托管构建后的前端大屏、32 个 OpenAPI 操作、SSE 历史回放和 M6 智能研判会话。

#### 1. 安装 Python 3.11 锁定环境（二选一）

**方式 A：使用 `uv`（推荐，自动下载独立 Python 3.11，不依赖本机全局 Python 版本）**
```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv -c deploy/constraints-py311.txt -e ".[m6,dev]"
```

**方式 B：使用传统 `venv + pip`（需本机已安装 Python 3.11）**
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -c deploy/constraints-py311.txt -e ".[m6,dev]"
```
> 若本机仅安装了更高版本 Python（如 Python 3.13）且不使用 `uv`，可去掉 `-c deploy/constraints-py311.txt` 直接执行 `python -m pip install -e ".[m6,dev]"`。

#### 2. 构建前端大屏（首次启动前必做）

> **重要**：`server/main.py` 在进程启动阶段检测并挂载 `dashboard/assets/` 静态目录，因此**必须先完成前端构建，再启动 Uvicorn**（否则访问首页会返回 `503 BOARD_MISSING`）。

```powershell
npm --prefix dashboard ci
npm --prefix dashboard run build
```

#### 3. 核验数据源并启动服务

```powershell
.\.venv\Scripts\Activate.ps1

# 检查当前数据加载状态（有 artifacts 或 data/raw CSV 时返回 0；完全无数据时返回非零诊断）
python -X utf8 -m server.release check

# 启动正式服务（注意保持 --workers 1，避免多进程争用同一 SQLite 会话库与运行目录）
python -m uvicorn server.main:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
```
> **使用 `uv run` 的注意事项**：若不手动激活 `.venv` 而改用 `uv run`，请务必加上 `--no-sync`（如 `uv run --no-sync uvicorn server.main:app --host 127.0.0.1 --port 8000 --workers 1`），防止 `uv` 按不含 `m6` 可选组的默认项目依赖重置 `.venv`。

启动后访问：
* **大屏与智能研判主页**：[http://127.0.0.1:8000/](http://127.0.0.1:8000/)
* **服务与各组件健康检查**：[http://127.0.0.1:8000/api/health](http://127.0.0.1:8000/api/health)
* **OpenAPI / Swagger 文档**：[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

#### 4. 发布版本热切换、回退与数据库在线备份（运维常用）

```powershell
# 查看当前生效与待切换版本
python -m server.release status

# 为指定发布版本绑定同版审计指标，并提交在线热切换（或回退至历史可用版本）
python -m server.release bind-audit --version 202606-v1 --source results
python -m server.release activate --version 202606-v1
python -m server.release check --require-predictions

# 对 SQLite 会话库执行在线安全备份与完整性校验（输出至 results/runtime/backups/）
python -m server.backup
```
更多运维与恢复规范详见 [`deploy/README.md`](deploy/README.md)。

---

### 流程二：Docker Compose 容器化一键启动

[`deploy/Dockerfile`](deploy/Dockerfile) 已内置双阶段构建（`node:22-slim` 编译前端 + `python:3.11-slim` 安装锁定后端依赖），无需在本机配置 Python 或 Node 环境。

```powershell
# 确保宿主机可写运行目录存在
New-Item -ItemType Directory -Force results\runtime | Out-Null

# 构建镜像并后台启动（默认映射至 127.0.0.1:8000）
docker compose -f deploy/compose.yaml up -d --build

# 查看容器状态、数据发布状态与运行日志
docker compose -f deploy/compose.yaml ps
docker compose -f deploy/compose.yaml exec app python -m server.release status
docker compose -f deploy/compose.yaml logs --tail 20 app

# 停止并移除容器
docker compose -f deploy/compose.yaml down
```

> **Docker 环境变量与挂载避坑提示**：
> 1. [`deploy/compose.yaml`](deploy/compose.yaml) 默认只读挂载 `../data/raw`、`../artifacts`、`../results`，并读写挂载 `../results/runtime`（相对路径均以 `deploy/` 目录为基准）。只要原始 CSV 放在 `data/raw/` 或发布包放在 `artifacts/`，直接运行上述命令即可自动识别。
> 2. 容器内 `THUNDER_ARTIFACTS_DIR` 固定为 `/app/artifacts`，因此传给 Compose 的 `LIGHTNING_RELEASE` **只能填纯版本号**（如 `202606-v2` 或 `202606-v1`，**不能带 `artifacts/` 前缀**）。
> 3. 若显式使用 `docker compose --env-file .env -f deploy/compose.yaml ...`，请将 `.env` 中的宿主机挂载目录写为绝对路径，并将 `LIGHTNING_RELEASE` 改为纯版本号。
> 4. 完全无数据时容器内的进程仍可访问诊断接口，但 Docker `HEALTHCHECK` 会标记为 `unhealthy` 以提醒缺少有效业务数据。

---

### 流程三：A 侧前端大屏独立预览、监听构建与离线快照

仅开发前端界面或脱离 C 侧后端独立预览原始 CSV 实况时使用（详见 [`dashboard/README.md`](dashboard/README.md) 与 [`realtime/README.md`](realtime/README.md)）：

#### 1. 启动 A 侧独立实况与 SSE 预览服务（`8070` 端口）

> A 侧独立脚本不自动读取 `.env`，默认从环境变量 `THUNDER_RAW_DATA_DIR`（未设置时回退到 `./02_原始数据`）读取 CSV；若你的 CSV 存放在 `data/raw`，先在终端设置 `$env:THUNDER_RAW_DATA_DIR = "data/raw"`。

```powershell
$env:THUNDER_RAW_DATA_DIR = "data/raw"
npm --prefix dashboard ci
npm --prefix dashboard run build
python -X utf8 dashboard/build_dashboard_data.py
python -X utf8 dashboard/serve.py
```
* 打开大屏预览：[http://127.0.0.1:8070/](http://127.0.0.1:8070/)
* 自动倍速回放入口：[http://127.0.0.1:8070/?live=1&start=50&speed=1&loop=0](http://127.0.0.1:8070/?live=1&start=50&speed=1&loop=0)

#### 2. 前端开发监听构建（配合 `8000` 或 `8070` 服务）

在另一个终端启动监听构建，每次保存源码会自动更新 `dashboard/assets/version.json`，在线页面每 30 秒或切回前台时会自动检测并提示刷新载入新界面：

```powershell
npm --prefix dashboard run dev
```

#### 3. 导出离线单日快照（无后端直开 `dashboard/index.html`）

```powershell
# 方式 1：从本地原始 CSV 导出指定日期的纯实况离线快照
$env:THUNDER_RAW_DATA_DIR = "data/raw"
python -X utf8 dashboard/build_dashboard_data.py --date 2026-06-15

# 方式 2：从运行中的 1.1.0 正式服务导出同版完整快照（所选日期有预测时包含已发布预报头）
python -X utf8 dashboard/build_dashboard_data.py --api http://127.0.0.1:8000 --date 2026-06-15
```
导出后可直接双击打开 `dashboard/index.html` 本地离线回放（无后端状态下不调用智能体问答）。

---

### 流程四：M6 雷电智能体命令行、外部 LLM 探测与线路风险评测

在激活 `.venv` 后，可脱离前端单独调试智能体、探测外部大模型连通性或运行评测：

```powershell
.\.venv\Scripts\Activate.ps1

# 1. 规则模式（默认，无需 API Key）命令行单句 / 连续多轮追问（使用临时库，退出即清）
python scripts/lightning_agent.py --message "FDR-05 风险怎么样？" --message "6月15日12:45"
python -m scripts.lightning_agent

# 2. 规则模式快速评测（smoke 套件，记录输出至 results/runtime/eval/）
python scripts/06_eval_m6_agent.py --planner rule --suite smoke

# 3. 接入外部大模型（DeepSeek / OpenAI 兼容接口）的标准流程：
#    先在 .env 完整填写 LIGHTNING_AGENT_BASE_URL / LIGHTNING_AGENT_MODEL / LIGHTNING_AGENT_API_KEY
#    显式执行探测（最多发送 2 次合成工具调用请求，验证中文与多工具回填）：
python scripts/lightning_agent.py --planner llm --probe
#    探测通过后，再将 .env 中 PLANNER 改为 llm 并重启正式服务（调用失败不会静默降级为规则模式）

# 4. 正式预测包到位后的线路风险排行/敏感性分析与 release 评测
python scripts/04_line_risk.py --time 2026-06-15T12:45:00 --product near --head 1
python scripts/06_eval_m6_agent.py --planner rule --suite release
```

---

### 流程五：B 侧离线数据工程与模型训练发布（v1 CPU / v2 GPU）

当你只有 8 个原始 CSV（位于 `data/raw/` 或通过 `THUNDER_RAW_DATA_DIR` 指定），需要在本地从零构建 DuckDB/Parquet 数仓并训练发布 `artifacts/<version>/` 预测包时执行（详见 [`pipeline/README.md`](pipeline/README.md) 与 [`scripts/README.md`](scripts/README.md)）。

#### 1. 创建独立的 B 侧训练环境（与在线 `.venv` 隔离）

```powershell
uv venv --python 3.11 .venv-b
uv pip install --python .venv-b -r pipeline/requirements-b.txt
.\.venv-b\Scripts\Activate.ps1
```

#### 2. 标准 M1–M3 流水线与 `202606-v1`（CPU 可复现版）+ PPT 第 5 章扩展复现

```powershell
python scripts/00_compute_smoke.py                              # 训练前算力/内存门禁 -> results/compute_smoke.json
python scripts/01_data_check.py                                 # M1：46 项 CSV/脱敏校验 + 格点重建 + EDA 图 + 审计报告
python scripts/etl_parquet_duckdb.py --publish-version 202606-v1 # M2：30 日分区 Parquet + DuckDB 视图 + 逐帧逐格对账
python scripts/02_train_model.py                                # M3：三产品 official 基线（compact_cpu Swin+MoE）训练、校准与推理
python scripts/03_train_experiment.py                           # M3：near 消融与损失对照（双种子复验）
python scripts/b_publish_and_report.py --version 202606-v1      # 原子发布 artifacts/202606-v1/ 并刷新评估与数仓报告
python scripts/04_ppt5_verify.py                                # PPT 第 5 章 Transformer/Swin/MoE/损失数值性质核验
python scripts/05_train_ppt5_aux.py --steps 956 --seeds 42 2026 # PPT 第 5 章 near 次数/强度辅助头（DFL vs NB + Gamma）对照
python scripts/04_ppt5_verify.py                                # 汇总更新 ppt5_report.md
python -m pytest tests/test_b_pipeline.py tests/test_ppt5.py -q
```
> 生成 `artifacts/202606-v1/` 后，将 `.env` 中 `LIGHTNING_RELEASE` 设为 `artifacts/202606-v1` 并重启正式服务，即可开启完整风险预测与研判报告功能。

#### 3. 完整 4 阶段 27 通道 `swin_m`（GPU 版 `202606-v2`）复现

需创建安装有 **CUDA 版 PyTorch** 的独立 `.venv-gpu` 环境（详见 [`docs/swin_m_design.md`](docs/swin_m_design.md)，发布产物不覆盖 `202606-v1`）：

```powershell
python scripts/08_swin_m_compute_smoke.py
python scripts/06_train_swin_m.py --mode official --epochs 8 --patience 3 --batch-size 24 --grad-accum 1 --num-workers 4 --no-grad-checkpoint
python scripts/06_train_swin_m.py --mode all --epochs 8 --patience 3 --batch-size 24 --grad-accum 1 --num-workers 4 --no-grad-checkpoint
python scripts/06_train_swin_m.py --mode aux --epochs 8 --patience 3 --batch-size 24 --grad-accum 1 --num-workers 4 --no-grad-checkpoint
python scripts/06_train_swin_m.py --mode transformer --epochs 8 --patience 3 --batch-size 16 --grad-accum 1 --num-workers 4
python scripts/07_publish_swin_m.py --version 202606-v2
```

---

### 流程六：旧版 0.1 Mock 对接网关（仅历史回归兼容）

`backend.app:app` 为项目早期的 0.1 Mock 占位网关，**不代表最终 PDF 1.1.0 接口契约，新大屏亦不兼容该服务**；仅保留用于旧底座路由回归测试，不可与正式服务同时占用 `8000` 端口：

```powershell
.\.venv\Scripts\Activate.ps1
python -m pytest -v tests/test_core_utils.py tests/test_backend_routes.py
python -m uvicorn backend.app:app --reload --host 127.0.0.1 --port 8000
```
（旧网关 Swagger UI 位于 `http://127.0.0.1:8000/docs`；显式设置 `THUNDER_PROVIDER_MODE=m6` 时旧问答路由可调用单轮兼容适配器。）

---

### 流程七：自动化测试与端到端（E2E）验证

```powershell
.\.venv\Scripts\Activate.ps1

# 1. C 侧后端、M6 智能体、公共底座与 SSE 回放单元/集成测试（无需外部数据，自动生成临时合成样本）
python -m pytest -q -ra tests/server tests/m6 tests/test_core_utils.py tests/test_backend_routes.py realtime/test_replay.py

# 2. 服务合成基准压测与 OpenAPI 契约导出一致性检查
python -m tests.server.benchmark --source fixture
python scripts/export_openapi.py

# 3. A 侧微批迟到/去重实验（生成 results/handoff_a_microbatch.json）
$env:THUNDER_RAW_DATA_DIR = "data/raw"
python realtime/microbatch.py

# 4. Playwright 真实浏览器端到端验证（需已执行 npm --prefix dashboard run build）
uv pip install --python .venv -c deploy/constraints-py311.txt -e ".[dev,m6,browser]"
python -m playwright install chromium --only-shell
$env:THUNDER_E2E_CSV = "data/raw"
python -m pytest -q dashboard/tests/test_server_e2e.py
python -m dashboard.tests.measure_service
```

---

## 5. 已实现成果摘要（B 侧 M1–M3 & C 侧 1.1.0 / M6）

* **C 侧 1.1.0 与 M6 雷电智能体**：
  * `server.main:app` 统一集成 31 条路径、32 个 OpenAPI 操作（含 A 侧 2 个 SSE 回放接口），支持不可变发布快照校验、实况 CSV 指纹回退、在线版本激活/回退、SQLite WAL 会话与幂等事务恢复及在线备份。
  * M6 基于 LangGraph 主图与三个子图、请求级权限策略及 7 个受控查询工具，支持最多 6 轮上下文追问、证据约束、五段式全域/当前条件研判报告导出及规则/LLM 双规划模式。
* **B 侧数据工程与模型流水线**：
  * **M1**：8 个 CSV schema/哈希/字段/外键/脱敏策略校验（**46 项全部 PASS**，含 3 项脱敏检查）、15 min 格点场重建、数据审计、4 张 EDA 图、5/15/30 分钟粒度对比；详见 `results/data_check.md` 与 `results/data_audit.md`。
  * **M2 汇总**：30 个日期分区 + 7 张表 Parquet、DuckDB 视图（时间/格点/线路/电流）、逐帧逐格对账一致、PDF 第 12 页示例查询核验、G1–G5 质量门与血缘。
  * **M3（`202606-v1`）**：`h1x24 / h3x8 / near` 标签与切分 `1911/334/349`、24 帧×24 通道严格因果特征、Swin-V2 风格 + 4 专家 top-2 局部 MoE、Platt/保序回归校准、val 逐头 CSI 阈值、冻结后 test、`near` 去 MoE / Focal / 加权 BCE / Tversky+BCE / Dice+BCE 双种子对照、模型卡、校准图与 `artifacts/202606-v1/` 原子发布。
  * **PPT 第 5 章覆盖扩展**：`pipeline/ppt5.py` 核验 2 层 4 头因果 Transformer（行和为 1、未来权重严格为 0）与 Swin/MoE 形状/门控/反传；`pipeline/losses.py` 实现全套损失与 Brier 分解 / 33 箱 DFL / NB / Gamma；`results/ppt5_report.md` 汇总概率头损失对照与 `near` 次数/强度辅助头双种子训练结果。
  * **完整 `swin_m`（`202606-v2`，GPU）**：4 阶段 Swin-V2 + 3 个局部 MoE block（`C=96/192/384/768`，`depths=2/2/18/2`，约 7,155 万参数），2 km × 24 帧 × 27 个严格因果通道，CUDA PyTorch + bf16 AMP 真实训练（含三产品 baseline ×2 种子、near 5 消融 ×2 种子、辅助头 ×2 种子、因果 Transformer 基准 ×2 种子）。报告归档于 [`results/releases/202606-v2/`](results/releases/202606-v2/)，根目录 `results/` 与 `figures/` 默认指向 v2，`v1` 归档于 [`results/releases/202606-v1/`](results/releases/202606-v1/)。

---

## 6. 文档索引

* **部署、运维与智能体（C 侧）**
  * [`deploy/README.md`](deploy/README.md) — 1.1.0 本地运行、Docker Compose、版本切换/回退、SQLite 备份恢复与智能体评测手册
  * [`docs/M6与C侧1.1.0最终架构设计方案.md`](docs/M6与C侧1.1.0最终架构设计方案.md) — M6 与 C 侧 1.1.0 架构设计方案
  * [`docs/M6与C侧1.1.0实施与验收记录.md`](docs/M6与C侧1.1.0实施与验收记录.md) — 本地实施基线、测试覆盖、实况对账与性能记录
  * [`docs/contracts/M6与C侧1.1.0接口验收矩阵.md`](docs/contracts/M6与C侧1.1.0接口验收矩阵.md) · [`docs/contracts/openapi.json`](docs/contracts/openapi.json) — 1.1.0 接口验收矩阵与 OpenAPI 契约
* **前端大屏与回放（A 侧）**
  * [`dashboard/README.md`](dashboard/README.md) — 三屏视图交互、离线快照导出、8070 预览与 8000 集成说明
  * [`realtime/README.md`](realtime/README.md) — SSE 历史回放语义与微批水位线实验说明
* **数据工程与模型训练（B 侧）**
  * [`pipeline/README.md`](pipeline/README.md) — B 侧 M1–M3 流水线口径、特征、校准与产物说明
  * [`docs/swin_m_design.md`](docs/swin_m_design.md) — 完整 4 阶段 GPU 版 `swin_m`（`202606-v2`）架构设计与复现指南
  * [`results/B_HANDOFF.md`](results/B_HANDOFF.md) · [`results/README.md`](results/README.md) — B → A/C 交接摘要与 `results/` 多版本目录结构
  * [`scripts/README.md`](scripts/README.md) — `scripts/` 下全部可执行脚本职责索引
* **历史遗留文档（仅早期底座参考）**
  * [`docs/COLLABORATION_GUIDE.md`](docs/COLLABORATION_GUIDE.md) · [`docs/contracts/API_AND_DATA_CONTRACTS.md`](docs/contracts/API_AND_DATA_CONTRACTS.md) — 初始 0.1 Mock 协作说明与旧契约
