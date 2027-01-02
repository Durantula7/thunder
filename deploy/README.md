# C 侧 1.1.0 运行手册

某地区电网 10 kV 线路脱敏样本（2026）。限本机或受控实训环境。会话号用于分隔教学上下文，没有用户认证和公网授权。请勿将原始数据、预测数组、快照、运行库、个人对话或密钥上传到代码仓库。结果不能用于生产调度。

## 1. 启动

从项目根目录按[快速开始](../README.md)安装。开发选用 Python 3.11、Node 22 和仓库锁文件。B 的模型训练另建环境。前端构建时只从 `results/metrics.json` 提取汇总信息。运行时由同一个 Uvicorn worker 提供 API、入口 HTML 和 assets。旧版 `backend.app` 独立运行。

- 本机环境变量优先于仓库根目录 `.env`。参见 [.env.example](../.env.example)。`THUNDER_APP_ORIGINS` 只在需要跨域开发时填写，以逗号分隔具体来源。
- 默认发布目录为 `artifacts/202606-v2`，可指定 `THUNDER_ARTIFACTS_DIR` 和其下的 `LIGHTNING_RELEASE`。只接受根目录内的版本。正式验收设置 `ALLOW_CSV_FALLBACK=false`。
- 课程 CSV 在 `THUNDER_RAW_DATA_DIR`，默认为 `data/raw`。实况模式以 `THUNDER_AUDIT_DIR` 下的 `data_quality.json` 核对八个源文件，默认使用仓库的 `results`。该模式不能生成预测和正式报告。
- `THUNDER_RESULTS_DIR` 默认为 `results`。服务写入其 `runtime` 子目录。会话默认使用 `runtime/agent_store.sqlite3`，本机可用 `AGENT_DB_PATH` 指向单独的持久化文件。避免多个进程共用运行目录。
- 无数据时 `python -m server.release check` 以非零码退出。可以单独启动 API 查看 `/docs`、`/api/health` 和 `/api/meta`。健康状态会列出受影响的组件，缺少预测不会产生全零结果。大屏缺构建时先运行 `npm --prefix dashboard run build`。

### Docker Compose

在仓库根目录运行。默认端口是本机 8000，使用 `APP_PORT` 改写。原始输入、发布包、审计输入采用只读挂载，服务仅写 `/app/results/runtime`。镜像不包含课程 CSV、发布包和会话库。没有有效数据时容器健康检查会失败，进程仍提供诊断接口。

```powershell
docker compose -f deploy/compose.yaml up -d --build
docker compose -f deploy/compose.yaml ps
docker compose -f deploy/compose.yaml exec app python -m server.release status
docker compose -f deploy/compose.yaml logs --tail 20 app
docker compose -f deploy/compose.yaml down
```

Compose 使用 shell 环境。若使用文件，显式指定 `docker compose --env-file .env -f deploy/compose.yaml ...`，将主机路径写为绝对路径，`LIGHTNING_RELEASE` 仅填版本名。相对挂载源以 `deploy` 目录为基准。容器内的审计目录固定为 `/app/audit`。Windows 下确保 Docker Desktop 能读取相应磁盘。不要将带密钥的 Compose 展开结果写进日志。备份、发布、回退命令在服务所在环境执行，容器中统一加前缀 `docker compose -f deploy/compose.yaml exec app`。

## 2. 切换、绑定审计与回退

1. 将 B 的完整版本放入只读发布根，确认有清单、实况事件分区、台账、预测和标签。每版唯一，不就地改写。检查程序核对产品日期、帧号、数组类型、形状、值域与文件指纹。缺标签的冷启动可保留可信预报，校验状态单独列出。
2. 确认当前生效版本，记录回退目标。对新目录先绑定同版审计源，随后激活。绑定需要 `data_quality.json`、`metrics.json`、`experiments.json` 和 `split.json`，不满足时审计接口保持不可用。绑定记录含源文件 SHA-256 摘要与项目内相对路径，容器只读挂载同份审计目录（`/app/audit`）时可直接核验摘要复用，跨主机独立目录迁移时重新执行 `bind-audit`。
3. `activate` 只提交切换请求。服务后台复核后发布，失败保留在用版本。轮询 `status`，核对 `active`、`requested` 的指纹及 HTTP `/api/meta` 版本，再检查 `verification_ready` 和健康组件。没有正在运行的服务时，`check` 只验证磁盘上选定的版本。
4. 回退时向 `activate --version` 传入上次确认可用的版号（如 `202606-v1`），重复上一步。重启优先恢复已生效的版本。已完成的幂等请求可重放旧结果，历史记录按原版查看。新写请求遇到 409 VERSION_CHANGED 时，刷新目录并重新确认条件和请求号。

```powershell
python -m server.release status
python -m server.release bind-audit --version 202606-v2 --source results
python -m server.release activate --version 202606-v2
python -m server.release status
python -m server.release check --require-predictions
# 回退至历史确认版本示例：
python -m server.release activate --version 202606-v1
```

## 3. 会话恢复与数据库迁移

SQLite 使用 WAL。会话、消息、轨迹、工具事实、证据、报告和幂等响应保存在同一个库。启动时检查 `user_version` 并顺序应用 [SQL 迁移](../src/thunder/storage/migrations/001.sql)。升级已知旧库会先备份。遇到更高版本或损坏时关闭写入与历史读取，数据查询独立可用。

- 上线前执行 `python -m server.backup`。默认生成时间戳命名的 `backups/*.sqlite3`，通过 SQLite 在线备份和完整性检查，拒绝覆盖已有文件。不要直接复制运行中的主文件。
- 回退代码或恢复时先停服，保留刚停用的主库和对应 WAL、SHM。把已核验的备份复制为新文件名，用匹配的代码和 `AGENT_DB_PATH` 在隔离目录验证历史页、报告、外键及版本，再切换。容器默认固定库名，先单独归档原目录，随后将验证过的副本放到新的可写运行目录并切换挂载。备份后的新消息/报告需要单独核对，不能静默丢弃。
- 正常重试沿用原会话、正文、`client_message_id`、`Idempotency-Key` 和 `expected_version`。原请求仍在运行时返回 409，崩溃后最长等待 75 秒回收执行权。会话切换和报告目录均以 `X-Session-Id` 隔离。日志保留请求号、版本、耗时与轨迹号，检查时避免口令及原始问题。

## 4. 智能体与模型

默认 `PLANNER=rule`，不联系外部端点。命令行会话使用临时库，退出后清除。按钮报告不调用模型。聊天最多六轮，共享查询、证据和报告生成逻辑。

```powershell
python scripts/lightning_agent.py --message "FDR-05 风险怎么样？" --message "6月15日12:45"
python -m scripts.lightning_agent
python scripts/06_eval_m6_agent.py --planner rule --suite smoke
```

外部模型可选。仅在允许外发当前问题和精简条件的环境，整组设置 `LIGHTNING_AGENT_MODEL`、`LIGHTNING_AGENT_BASE_URL`、`LIGHTNING_AGENT_API_KEY`。本机项目变量整组未设置时才读取 `OPENAI_MODEL`、`OPENAI_BASE_URL`、`OPENAI_API_KEY`。不混用端点和密钥。先显式执行 `python scripts/lightning_agent.py --planner llm --probe`，会发送最多两次合成请求，可能计费。确认中文、多工具调用和错误回填通过后，再显式设置服务的 `PLANNER=llm` 并重启。启动只检查配置与客户端初始化，端点连通性以探测和实际请求为准。配置无效或调用失败时不会自动切换到规则模式。

## 5. 可复现检查

```powershell
python -m pytest -q -ra tests/server tests/m6 tests/test_core_utils.py tests/test_backend_routes.py realtime/test_replay.py
python -m tests.server.benchmark --source fixture
python scripts/export_openapi.py
python -m pip install -c deploy/constraints-py311.txt -e ".[dev,m6,browser]"
python -m playwright install chromium
python -m pytest -q dashboard/tests/test_server_e2e.py
```

合成数据由测试在临时目录生成，只验证程序。浏览器测试自行启动隔离端口，要求已构建前端。指定 `THUNDER_E2E_CSV` 为课程原始文件目录后，可运行真实实况用例及 `python -m dashboard.tests.measure_service`。B 侧单独安装 [训练依赖](../pipeline/requirements-b.txt)，使用隔离输出执行 `python -m pytest -q tests/test_b_pipeline.py tests/test_ppt5.py`。

正式预测包到位后，在主机环境执行以下步骤。设置 `THUNDER_RECONCILE_RELEASE` 为要独立复算的同一目录，避免无包时自动跳过。评测使用独立运行目录，按显式选择的 `LIGHTNING_RELEASE` 加载数据，确保它与服务版本一致。若需要真实模型评测，先确认探测通过，再单独运行 `--planner llm --suite release`。

```powershell
python -m server.release check --require-predictions
python -m pytest -q tests/server/test_domain_reconciliation.py -ra
python scripts/04_line_risk.py --time 2026-06-15T12:45:00 --product near --head 1
python scripts/06_eval_m6_agent.py --planner rule --suite release
```

smoke 记录在 `results/runtime/eval/<运行号>/`。缺包时正式评测非零退出。正式套件通过并检查齐全后，才发布 `agent_trace.json`、`agent_eval.md`、`risk_report.md`。线路敏感性另由 04 脚本输出。生成文件留在受控环境，分享前检查内容和数据来源。
