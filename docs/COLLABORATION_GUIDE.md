# 团队协作开发手册（某地区 10 kV 配电网雷电风险预测与雷电智能体）

> **核心协作原则：对外守契约，对内全自治。**  
> 本手册只规定**任务书不可妥协的统一口径、目录所有权、模块交接契约与安全红线**，**绝不干涉**各模块负责人的内部实现思路、算法模型、前端框架或工具选型。

---

## 一、三人分工与目录所有权矩阵

六个必做模块（M1–M6）按上下游自然边界拆分为三条并行开发线：

| 成员 | 负责模块 | 独占工作目录 / 交付入口 | 自由决策范围（手册不干涉） |
|---|---|---|---|
| **A（前端与数据入口）** | **M1** 数据校验与时空口径<br>**M4** 线路风险与态势大屏 | `scripts/01_data_check.py`<br>`notebooks/01_eda.ipynb`<br>`scripts/04_line_risk.py`<br>`dashboard/`（整目录可自由重构）<br>`reports/dashboard_design.md` | EDA 绘图风格、大屏前端技术栈（原生 / Vue / React + ECharts / Plotly 离线包）、热力平滑实现方式、UI 视觉主题 |
| **B（大数据与实时流）** | **M2** 大数据 ETL 与批处理<br>**M5** 实时回放与流式链路 | `scripts/etl_parquet_duckdb.py`<br>`realtime/`<br>`backend/routes_realtime.py`（或实现 `RealtimeProvider`） | ETL 脚本组织方式、压测与微批实现写法、Kafka / Flink 部署形态或本地 SSE 降级实现细节 |
| **C（算法、智能体与底座）** | **M3** 风险预测与评估<br>**M6** 雷电智能体<br>**共享底座维护** | `src/thunder/`、`backend/app.py`<br>`scripts/02_*`、`scripts/03_*`<br>`notebooks/02_predict_eval.ipynb`<br>`scripts/agent_tools.py`<br>`scripts/lightning_agent.py`<br>`backend/routes_agent.py` | 特征工程、模型族与深度结构选型、时间切分细节、概率校准策略、Agent 提示词与编排内部细节 |

> **防冲突铁律**：每人仅修改自己领地内的文件；`src/thunder/` 与 `docs/contracts/` 为公共契约层，任何字段变更须三方同步后再合并至 `main`。

---

## 二、全局不可妥协硬口径（源自任务书与数据字典）

无论各模块内部采用何种技术实现，以下口径全队必须 100% 一致：

1. **原始数据包现实说明**：下发的 `02_原始数据/` 仅包含 8 个 UTF-8 with BOM 的 CSV 文件（无预置 `.npz` / `SHA256SUMS.txt` / 脚本）。M1 负责自建校验基线并由 CSV 重建 15 min 格点场，M2 负责用数仓复算对账，**总入格落雷次数须严格等于 `372,914`**（总明细 `378,741`，入格率 `98.46%`；`2026-06-15` 入格 `12,076` 条）。
2. **空间网格口径**：`65 行 × 71 列 = 4,615 格`，每格 `2 km × 2 km`；`row` 自南向北递增（`0..64`），`col` 自西向东递增（`0..70`）；`cell_id = row * 71 + col`；**大屏地图必须上北下南**（热力绘制前确保不镜像颠倒）。
3. **时间与帧口径**：虚拟时间 `2026-06-01 00:00:00 ~ 2026-06-30 23:45:00`（Asia/Shanghai），15 min 一帧共 `2,880` 帧；24 h 跨度 = 96 帧，可构完整 24 h 标签为 `2,784` 帧（`0..2783`）；任意请求时刻向下对齐到不晚于它的 15 min 帧。
4. **三条产品线口径**（由 15 min 落雷场重建，分别训练、分别选阈值、分别报告）：
   - `1h_x_24`（24 头）：每头 4 帧（1 h），$Y_k = \mathbb{1}[\sum_{j=4(k-1)}^{4k-1} L_{t+j} > 0]$
   - `3h_x_8`（8 头）：每头 12 帧（3 h），$Y_s = \mathbb{1}[\sum_{j=12(s-1)}^{12s-1} L_{t+j} > 0]$
   - `1h_3h`（2 头）：$\text{head}_0 = Y_1$（0–1 h），$\text{head}_1 = \mathbb{1}[Y_1+Y_2+Y_3 > 0]$（0–3 h）
5. **线路风险官方公式与等级阈值**（可直接复用 `src/thunder/risk_rules.py`，避免大屏与智能体数值漂移）：
   - `risk_score = 杆塔所在格原始概率均值 × (voltage_kv / 10) × (1 + min(historical_fault_count, 5) × 0.04)`
   - 等级：`≥ 0.50` 红、`≥ 0.35` 橙、`≥ 0.20` 黄、其余蓝；`exposed_towers` 为原始概率 `≥ 0.35` 的杆塔数
   - **严禁将平滑后的视觉热力概率用于预测校验或线路风险计算**；**严禁表述为“某基杆塔将遭雷击”**
6. **数据合规与安全六条红线**：
   - 原始 CSV 严禁上传公共代码托管平台或公网云盘（仅本地离线分发，`.gitignore` 已默认拦截）；
   - 外部 LLM 密钥仅存本机 `.env`（严禁写入脚本、文档或提交 Git）；
   - 对外统一表述为“**某地区电网 10 kV 线路脱敏样本（2026）**”，不得还原真实地名、单位与线路名；
   - 大屏不得叠加真实地图底图；
   - 严禁写死结果、用随机数冒充实时流、或用测试集参与调参/选阈值/拟合校准器；
   - 无 Kafka/Flink 改用本地 SSE 回放、无外部 LLM 改用规则规划器时，须在页面与报告中如实标注。

---

## 三、本地环境准备与 1 分钟并行联调

### 3.1 环境搭建（极简底座，各人自加业务依赖）

底座 `pyproject.toml` 刻意只声明 `fastapi`、`uvicorn`、`pydantic`、`python-dotenv`（及测试 `pytest`、`httpx`）。请各人在激活公共 `.venv` 后，按自己模块的选型自由安装所需库（可写入各自 `requirements-a.txt` / `requirements-b.txt` / `requirements-c.txt` 或补充至 `pyproject.toml` 可选组）：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
Copy-Item .env.example .env
```

在 `.env` 中将 `THUNDER_RAW_DATA_DIR` 指向你本机存放 8 个原始 CSV 的路径（或直接拷贝 CSV 到本机 `data/raw/`，Git 会自动忽略）。

### 3.2 第一天无需等上游：直接用底座 Mock 路由联调

```powershell
# 启动统一网关（默认挂载内存 Mock 占位实现，零 CSV 依赖）
uvicorn backend.app:app --reload --host 127.0.0.1 --port 8000
```

- 浏览器打开 `http://127.0.0.1:8000/` 可使用联调检测占位页测试全部接口与 SSE；
- 打开 `http://127.0.0.1:8000/docs` 查看全部交互式 OpenAPI 接口文档；
- 网关已默认开启 CORS，A 如采用独立前端开发服务器（如 Vite / Live Server 等任意端口），可直接请求 `http://127.0.0.1:8000/api/*`。

---

## 四、如何把真实模块接入 `backend/` 路由（两种零冲突方式）

所有接口请求/响应格式与 `data/` 最小交接文件契约详见 [API_AND_DATA_CONTRACTS.md](contracts/API_AND_DATA_CONTRACTS.md)。当你完成自己模块的真实代码后，有两种零冲突方式接入网关：

### 方式一：实现 Provider 协议并注册替换（推荐，不改任何路由文件）

底座在 `backend/providers.py` 定义了 3 个极简协议：
- `FrameProvider`（`get_meta()`, `get_frame(frame_idx, product, head_idx)`）
- `RealtimeProvider`（`stream_frames(...)` 异步生成器）
- `AgentProvider`（`is_llm_configured()`, `chat(req)`）

示例（以 B 接入真实 SSE 流、C 接入真实智能体为例）：

```python
from backend.registry import register_agent_provider, register_realtime_provider

# 在应用启动钩子或你自己的启动入口中注册替换默认 Mock：
register_realtime_provider(MyRealStreamProvider(...))
register_agent_provider(MyRealLightningAgentProvider(...))
```

### 方式二：直接接管各自归属的路由文件

- **B** 可直接修改 `backend/routes_realtime.py` 内部逻辑，只要保持 `GET /api/realtime/stream` 的查询参数与 SSE `event: frame` / `event: complete` 载荷契约不变；
- **C** 可直接修改 `backend/routes_agent.py` 与 `backend/routes_frames.py`（或通过 `register_frame_provider` 注入真实数据读取器）。

---

## 五、任务书交付物与通用验收清单

### 5.1 各模块核心交付路径速查

| 模块 | 负责人 | 任务书规定交付路径 |
|---|---|---|
| **M1** | A | `scripts/01_data_check.py`、`notebooks/01_eda.ipynb`、`figures/eda/`（4 张）、`results/data_check.md`、`results/data_audit.md` |
| **M2** | B | `scripts/etl_parquet_duckdb.py`、`results/bigdata_perf.md`、`results/data_quality.json`、`results/lineage.md` |
| **M3** | C | `scripts/02_train_model.py`、`scripts/03_train_experiment.py`、`notebooks/02_predict_eval.ipynb`、`results/metrics.json`、`results/ablation.md`、`results/eval_report.md`、`results/model_card.md`、`figures/calibration/` |
| **M4** | A | `scripts/04_line_risk.py`、`results/line_risk_sensitivity.md`、`results/line_risk_brief.md`、`dashboard/index.html`（离线可开）、`dashboard/build_dashboard_data.py`、`reports/dashboard_design.md`、大屏截图 |
| **M5** | B | `realtime/replay_producer.py`、`realtime/flink_sql/`、`realtime/replay_gateway.py`、`results/realtime_report.md`、运行记录与截图 |
| **M6** | C | `scripts/agent_tools.py`、`scripts/lightning_agent.py`、`results/agent_trace.json`、`results/risk_report.md`、`results/agent_eval.md` |

### 5.2 联调与答辩前必检反例（任务书第八节）

- [ ] **可倒查**：任抽一条结果数字，能追溯到原始 CSV、脚本与参数；
- [ ] **大屏一屏适配**：1920×1080 下 `document.documentElement.scrollHeight <= window.innerHeight + 2`，1366×768 与 2560×1440 等比缩放无重排裁切；
- [ ] **地图方向与热力隔离**：热力团、线路、实况落雷点同位非镜像；调阈值/平滑 σ 不改变线路风险分与校验指标；
- [ ] **断流保护**：停掉后端或 SSE 推流，大屏明确提示“断流 / 等待数据”，不白屏不卡死；
- [ ] **智能体护栏**：对带电作业、24 h 巡检排班、跳闸概率、单塔定位拒答或改问；缺参数先追问；非法参数返回中文错误而非堆栈；
- [ ] **Git 安全检查**：合并前执行 `git status` 确认无任何 `.csv` / `.parquet` / `.npz` / `.env` 被误跟踪。

---

## 六、Git 分支协作规范

1. **私有仓库协作**：仅使用私有 Git 仓库或局域网 Git，严禁将仓库设为公开。
2. **分支划分**：
   - `main`：稳定可联调主分支（每次合入前须通过 `pytest -v`）
   - `feat/a-m1-m4`：A 开发分支
   - `feat/b-m2-m5`：B 开发分支
   - `feat/c-m3-m6`：C 开发分支
3. **契约变更流程**：如需在 `src/thunder/schemas.py` 或 `docs/contracts/` 新增/修改字段，先在群内同步确认，提交到 `main` 后三方各自 `git pull --rebase origin main`。
