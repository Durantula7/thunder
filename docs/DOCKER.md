# Docker 一键部署说明（Windows：`setup.bat` + `start.bat`）

本文档说明本仓库的 Docker 容器化方式、数据存储位置、数据库选择以及一键脚本用法。

## 1. 这个项目用 MySQL 吗？用了哪些数据库？

**没有使用 MySQL、PostgreSQL、Redis 等独立数据库服务。** 按 PDF 分工与任务书，数据层是文件型/嵌入式方案：

| 存储 | 位置（容器内） | Docker 卷 | 内容 |
|---|---|---|---|
| **DuckDB**（嵌入式文件数据库） | `/app/data/warehouse/thunder.duckdb` | `thunder_data` | schema `b_warehouse`：`events`、`events_query`、`events_current`、`events_by_line`、`events_by_cell`、`events_by_frame` 及 7 张表视图；处理查询/对账/分析 |
| **Parquet** | `/app/artifacts/<version>/events/date=*/part-*.parquet`、`tables/*.parquet` | `thunder_artifacts` | 落雷明细（30 个日期分区 + `event_id`）、其余 7 张表 |
| **NumPy `.npy` / `.npz`** | `/app/artifacts/<version>/predictions/<product>/*.npy`、`labels/<product>/*.npy`；`/app/data/processed/*.npz`、`labels/*.npy` | `thunder_artifacts`、`thunder_data` | 三产品逐日格点概率/标签；15 min 格点场、气象张量、标签缓存 |
| **JSON / 文本** | `/app/artifacts/<version>/manifest.json`、仓库 `results/*.json`、`*.md`；setup 默认写 `/app/results` 卷 | `thunder_artifacts`、`thunder_results_store`、宿主机 `results/` | 发布清单、指标、质量门、血缘、模型卡、消融报告；`setup.bat --train` 时写回宿主机 `results/` 与 `figures/` |
| **模型权重/校准器** | `/app/artifacts/<version>/models/<product>/`（另存 `data/processed/runs/`） | `thunder_artifacts` | `model.pt`、`calibration.joblib`、`test_freeze.json`、`config.json` |
| 原始 CSV（只读输入） | 仅 setup 容器内 `/raw` | 不落卷、不进镜像 | 8 个原始 CSV，由 `setup.bat --data-dir` 挂载；导入后持久化到上面各卷 |

> DuckDB 是进程内嵌入式数据库，不是独立服务，因此不需要也不能作为单独 MySQL 式容器运行。如果强行引入 MySQL，需要 C 按 PDF 1.1.0 重写查询层并改掉 Parquet/DuckDB 契约，目前没有必要，也不符合 PDF。当前容器架构因此是：**backend 容器 + frontend 容器 + 一次性 setup/data 容器**，没有 DB 容器。

## 2. 容器与网络

| 服务 | 镜像 | 作用 | 端口（默认） |
|---|---|---|---|
| `backend` | `thunder-backend:local`（Python 3.11 + FastAPI 依赖） | FastAPI ASGI 服务；启动时自动检测：存在 `/app/server/main.py` 则用 `server.main:app`（C 的 PDF 1.1.0 实现），否则用旧底座 `backend.app:app`（Mock 联调） | `${BACKEND_PORT:-8000}` → 8000 |
| `frontend` | `thunder-frontend:local`（Node 22 构建阶段 + nginx 1.27 运行阶段） | 自动适配 A 的前端：`dashboard/` 无 `package.json` 时按静态站点发布；有 `package.json` 时执行 `npm ci/install + npm run build`，取 `dist/index.html`（Vite 默认）或 `build/index.html` 发布；`/api/` 反向代理到 `backend:8000`，SSE 关闭缓冲并延长超时 | `${FRONTEND_PORT:-8080}` → 80 |
| `setup` | `thunder-data:local`（Python 3.11 + PyTorch CPU + B 依赖） | 一次性数据导入/可选训练容器，由 `setup.bat` 调用；不常驻 | 无 |

- 顶层 Compose 项目名固定为 `thunder`；命名卷：`thunder_data`、`thunder_artifacts`、`thunder_figures`、`thunder_results_store`、`thunder_figures_store`。
- `backend` 只读挂载代码（`backend/ src/ server/ realtime/ pipeline/ scripts/ tests/ reports/`）与数据卷（`data:ro`、`artifacts:ro`）；`results/` 可写；`figures` 卷用于运行时图表；LLM 环境变量（`PLANNER`、`LIGHTNING_AGENT_*`、`OPENAI_*`）从 `.env.docker`/宿主环境注入，不写入镜像。
- `setup` 只读挂载代码、`/seed-artifacts`（宿主机 `artifacts/`）与 `/seed-results`（`results/official_runs.json`、`results/runs/`），可写 `data` / `artifacts` 卷；默认把 M1/M2 报告写进 `thunder_results_store`/`thunder_figures_store` 卷，**不弄脏 git 跟踪的 `results/`、`figures/`**；只有 `--train` 时才把宿主机 `results/`、`figures/` 额外挂进容器写回训练报告。原始 CSV 通过 `-v <data-dir>:/raw:ro` 临时只读挂载。
- **当前仓库状态说明**：截至本分支，A 的正式 Vue 三屏与 C 的 `server/main.py`（PDF 1.1.0 接口）尚未合入；因此 `start.bat` 现在启动的是 **旧 Mock 后端 + 占位联调页**。但容器已经按**全组最终形态**预留并覆盖三部分：A 的前端多阶段 Node 构建 + nginx、C 的后端 + realtime router + LLM 环境变量 + 测试依赖、B 的数据导入/训练容器与数据卷。
- **全组合入后的切换方式**：
  - A 把 Vue 3 + TypeScript 工程放入 `dashboard/`（含 `package.json`，`npm run build` 输出 `dist/index.html` 或 `build/index.html`）后，执行 `start.bat rebuild frontend`。修改源码后也需要重新 `rebuild frontend`（镜像已内置构建产物，不再 bind mount `dashboard/`）。
  - C 新增 `server/main.py` 后：若只新增代码文件（无新依赖），`start.bat restart backend` 会自动切换到 `server.main:app`，并可直接 `import realtime.replay_gateway`（已挂载 `realtime/`）；若新增 Python 依赖，把依赖加入 `docker/backend/requirements.txt` 后执行 `start.bat rebuild backend`。
  - B 新增数据/模型或重新训练：`setup.bat --train` 会在容器内完整运行 B 流水线并发布 `artifacts/<release>/`；仅导入数据/已有 artifacts 时执行 `setup.bat`。
  - 切回旧 Mock 可清空 `.env.docker` 中 `APP_MODULE`（或设为 `backend.app:app`）；强制指定 C 入口可设 `APP_MODULE=server.main:app`。

## 3. 前置条件

1. Windows 10/11 + Docker Desktop（含 Docker Compose v2），且已启动 Docker Desktop。
2. 8 个原始 CSV（目录中须包含 `lightning_points_202606.csv`、`weather_1h_2km.csv`、`grid_2km.csv`、`faults.csv`、`lines.csv`、`towers.csv`、`measures_library.csv`、`regulations_index.csv`）。
3. 首次构建需联网拉取基础镜像与 Python 依赖；后续启动不需要联网。

## 4. `setup.bat`：一次性构建镜像 + 导入数据

`setup.bat` 会把原始 CSV 只读挂载进 `setup` 容器执行：

1. M1 校验（`scripts/01_data_check.py`）→ 写入 `thunder_data` 卷与 `results/`；
2. M2 入仓（`scripts/etl_parquet_duckdb.py`）→ 生成 30 个 events 分区 + 7 张表 + DuckDB 视图 + v0-data；
3. 若 `--train`：执行 M3 全流程（冒烟 → 正式三产品训练 → 消融/双种子 → 发布 `artifacts/<release>/`），CPU 训练约 15–25 分钟；否则若宿主机 `artifacts/<release>/manifest.json` 存在（比如从队友处拷贝到本地 `artifacts/`），自动导入到 `thunder_artifacts` 卷；都没有则只完成数据导入并给出提示；
4. 若存在正式版本 manifest，则从仓库只读的 `results/official_runs.json` + `results/runs/` 复制 run 摘要到结果卷，刷新指标/质量报告（G5 通过）；
5. 运行 `verify_setup.py` 自检卷内数据与版本。

```bat
:: 自动探测原始 CSV 目录（THUNDER_RAW_DATA_DIR / data\raw / 相邻课程目录）
setup.bat

:: 推荐：显式指定原始数据目录
setup.bat --data-dir "C:\school\lightening\能源信息系统设计综合实践\02_原始数据"

:: 在容器内完整训练并发布（CPU 较慢，约 15–25 分钟）
setup.bat --data-dir "C:\path\to\02_原始数据" --train

:: 自定义版本/端口/步数、强制重建镜像
setup.bat --data-dir "C:\path\to\raw" --release 202606-v1 --backend-port 8000 --frontend-port 8080 --rebuild
```

参数：

| 参数 | 说明 |
|---|---|
| `--data-dir <path>` | 8 个原始 CSV 所在目录（只读挂载）；省略时自动探测 |
| `--train` | 在 setup 容器内执行完整 B 流水线（训练+消融+发布），耗时较长 |
| `--release <ver>` | 发布版本，写入 `.env.docker`（默认 `202606-v1`） |
| `--steps <n>` | `--train` 时每个 run 的训练步数（默认 956） |
| `--backend-port <port>` | 后端宿主机端口（默认 8000） |
| `--frontend-port <port>` | 前端宿主机端口（默认 8080） |
| `--no-build` | 跳过镜像构建 |
| `--rebuild` | `--no-cache` 重建镜像 |
| `--help` | 帮助 |

说明：
- `.env.docker` 首次由 `docker/.env.example` 复制生成；被 `.gitignore` 忽略，可自行修改端口等。
- `setup.bat` 不把原始 CSV 打进镜像，也不提交到 git；派生数据写入 Docker 命名卷。
- 默认（不带 `--train`）setup **不会修改**仓库中受 git 跟踪的 `results/` 和 `figures/`；容器内重新生成的报告位于 `thunder_results_store` / `thunder_figures_store` 卷。需要更新宿主机报告时使用 `--train`（会写回 `results/`、`figures/`）。
- 如果只想更换数据或重新导入，直接重跑 `setup.bat` 即可；若需要完全清空数据卷，先 `start.bat reset --yes` 再 setup。

## 5. `start.bat`：启动/停止前后端容器

```bat
start.bat                 :: 等价于 up：启动 backend + frontend
start.bat up              :: 构建（缓存）并启动前后端，等待健康检查
start.bat backend         :: 只启动后端
start.bat frontend        :: 启动前端（会自动启动其依赖 backend）
start.bat stop            :: 停止 backend + frontend（保留容器和数据卷）
start.bat stop frontend   :: 只停止前端
start.bat stop backend    :: 只停止后端（前端会保留但 /api 暂时 502）
start.bat restart         :: 重启全部并等待健康
start.bat restart backend :: 重启后端（例如 C 新增 server/main.py 后切换）
start.bat restart frontend:: 重启前端（例如 A 替换 dashboard/ 后）
start.bat status          :: 查看容器状态与前后端健康
start.bat logs            :: 跟踪全部日志；start.bat logs backend/frontend
start.bat down            :: 删除容器和网络，保留数据卷
start.bat rebuild         :: 无缓存重建并启动；可加 backend/frontend
start.bat reset           :: 删除容器、网络、数据卷（默认交互确认；--yes 跳过确认）
start.bat help            :: 查看帮助
```

启动后默认地址：

- 前端：`http://127.0.0.1:8080/`
- 后端健康：`http://127.0.0.1:8000/api/health`
- Swagger UI：`http://127.0.0.1:8000/docs`

> 端口以 `.env.docker` 中 `BACKEND_PORT` / `FRONTEND_PORT` 为准，可用 `setup.bat --backend-port ...` 或在 `.env.docker` 修改，然后重新执行 `start.bat up`。

## 6. 数据持久化与重置

- `start.bat down` / `stop` / `restart`：**不会**删除 `thunder_data`、`thunder_artifacts`、`thunder_figures`、`thunder_results_store`、`thunder_figures_store`；再次 `start.bat up` 即可复用已导入数据。
- `start.bat reset --yes`：等价 `docker compose down -v`，删除以上数据卷；之后需要重新 `setup.bat`。
- 查看卷：`docker volume ls` 可见 `thunder_data`、`thunder_artifacts`、`thunder_figures`、`thunder_results_store`、`thunder_figures_store`。
- 备份/迁移：在 Docker Desktop 或用容器把卷打包；原始 CSV 不进入镜像，需单独保管。

## 7. 常见问题

| 现象 | 处理 |
|---|---|
| `Docker CLI / Docker daemon is not available` | 启动 Docker Desktop，等引擎就绪后重试 |
| 构建时下载依赖很慢/失败 | 检查网络或配置 Docker/PyPI 镜像源；`setup.bat --no-build` 可跳过已构建镜像 |
| `Raw CSV directory not found` | 用 `--data-dir` 显式指定含 8 个 CSV 的目录 |
| setup 提示缺少 `202606-v1` artifacts | 运行 `setup.bat --train` 训练，或把队友生成的 `artifacts/202606-v1/` 复制到本地后再 `setup.bat` |
| 8080/8000 端口被占用 | 脚本会提示备用端口，例如 `setup.bat --backend-port 18000 --frontend-port 18080`，随后 `start.bat up`；或直接修改 `.env.docker` 后重跑 `start.bat up`（Compose 会自动重建端口） |
| 前端页面是“底座联调检测页” | 当前只有 A 的占位页；A 交付 `dashboard/` 后执行 `start.bat rebuild frontend` |
| 后端接口仍为旧路由 | 当前容器自动加载旧 `backend.app:app`；C 合入 `server/main.py` 后 `start.bat restart backend`，依赖变化则 `start.bat rebuild backend` |
| `start.bat reset` 误删数据卷 | 数据卷删除无法恢复；重新执行 `setup.bat` 导入 |

## 8. 全组容器内测试命令（预留空间，A/C 合入后直接使用）

容器入口支持参数透传：`docker compose run --rm backend <命令>` / `docker compose run --rm setup <命令>` 会直接执行命令，不再启动服务。

```powershell
# C / 旧底座：后端、路由、核心工具测试（镜像已含 pytest + httpx）
docker compose --env-file .env.docker run --rm backend python -m pytest tests/test_backend_routes.py tests/test_core_utils.py -q
# C 新增测试（约定命名如 tests/test_c_*.py 或 tests/test_server_*.py）
docker compose --env-file .env.docker run --rm backend python -m pytest tests/test_server_*.py -q

# B：数据/模型测试（data 镜像含 pytest/torch；/-v 挂载原始 CSV 可跑全部 11 项，不挂时 2 项 raw 依赖测试自动 skip）
docker compose --env-file .env.docker run --rm setup python -m pytest tests/test_b_pipeline.py -q
docker compose --env-file .env.docker run --rm -v "C:\path\to\02_原始数据:/raw:ro" setup python -m pytest tests/test_b_pipeline.py -q

# 容器内调 B 全量训练（CPU）并发布
setup.bat --data-dir "C:\path\to\02_原始数据" --train

# A：若 dashboard/ 已有 package.json 与 test 脚本
docker run --rm -v "${PWD}\dashboard:/app" -w /app node:22-alpine sh -c "npm ci; npm test"
```

- 前端构建与后端/智能体服务在 Compose 同一网络；A 的 `realtime/replay_gateway.py` 由 C 在 `server/main.py` 中挂载，nginx 已为 `/api/replay` SSE 配置长超时与关闭缓冲。
- 如 C 需要额外的查询/报告持久化，可写入 `/app/results`（唯一可写代码相关挂载）；如需额外数据库/中间件，C 可在 compose 中新增 service 并保持 `setup.bat`/`start.bat` 的调用方式不变。

## 9. 与 PDF 部署约定的对应

- Python 3.11 容器（backend/data 均基于 `python:3.11-slim`）；
- 代码、数据、artifacts 挂载为只读，运行期仅 `results/` 可写；
- `LIGHTNING_RELEASE` 默认指向 `RELEASE_VERSION`（默认 `202606-v1`）；
- 前端与 API 同源（nginx 反代 `/api`），A 的 `?live=1` SSE 可直接工作；
- 训练与演示依赖分离：`thunder-data` 镜像装训练依赖（PyTorch CPU），`thunder-backend` 镜像只装推理/服务依赖。
