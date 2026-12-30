# 团队协作开发手册（某地区 10 kV 配电网雷电风险预测与雷电智能体）

> **分工与接口更新说明（重要）**：现行分工以《雷电风险预测与智能研判_三人开发指南》PDF 为准——**A=前端与回放（M4 界面 / M5 / M2 微批）；B=数据与模型（M1 / M2 汇总 / M3）；C=后端与智能体（M4 线路计算 / M6 / M2 性能与集成）**。本文件下方第 1 节及旧 `data/predictions`、旧 0.1 Mock 接口说明为初始底座遗留，不再作为分工与最终接口依据；B 已实现部分见根目录 `README.md`、`pipeline/README.md` 与 `results/B_HANDOFF.md`。C 的 PDF 1.1.0 接口与 A 的 replay router 落地后应同步替换本文件旧章节。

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

## 五、M1–M6 各模块详细任务说明与交付物清单

> 以下仅提炼任务书对各模块**“必须做什么（功能目标、硬口径、必交产物）”**的完整要求；**每个模块内部采用什么算法模型、代码结构、前端框架或工程工具，均由对应负责人自主决定，手册不做干涉。**

### 5.1 M1 数据校验与时空口径（负责人：A）

- **模块定位**：全项目数据入口，确保 8 个原始 CSV 完整可信、口径统一，为下游 M2/M3/M4 提供经对账的 15 min 格点场与数据画像。
- **核心任务**：
  1. **完整性校验与基线固化**：因实发数据包仅含 8 个 CSV，需自建并固化 `SHA256SUMS.txt` 与 `manifest.json` 校验基线（任一文件缺失或被修改即报错停止）；核查记录数、字段类型、脱敏约束、台账外键（10 条线路 / 2,272 基杆塔 / 23 条故障）与时间跨度。
  2. **15 min 格点场复算重建**：将 `lightning_points_202606.csv`（378,741 条，入格 372,914 条 / 98.46%）按 15 min 帧聚合为 `2,880 × 65 × 71` 落雷次数与最大雷电流幅值场，按契约输出 `data/processed/lightning_grid_15min.npz` 供 M2 逐帧对账与下游复用。
  3. **时空口径分析与 EDA**：绘制 4 张 EDA 图（15 min 落雷时序、上北下南落雷空间热力图、标签正样本率随时间变化、气象 ~57.6% 缺测空间分布）；复算对比 5 min / 15 min / 30 min 时间分辨率对帧数与正样本率的影响；按三条产品线口径统计起点及各段正样本率。
  4. **数据审计报告**：核查数据边界（仅 2 km、气象缺测 ~57.6%、故障仅 23 条），并在报告中列出至少 **3 条典型口径错误示例**（随机打乱时间切分、起报后未来信息泄漏、将 2 km 格点概率说成塔级结论）。
- **任务书必交产物**：`scripts/01_data_check.py`、`results/data_check.md`、`notebooks/01_eda.ipynb`、`figures/eda/`（4 张）、`results/data_audit.md`。

---

### 5.2 M2 大数据 ETL 与批处理（负责人：B）

- **模块定位**：全项目列式数据底座，验证列式存储加速、批处理复算一致、放大压测与微批流式语义，建立质量门与数据血缘。
- **核心任务**：
  1. **列式入仓与查询视图**：将落雷明细按日期分区写入 Parquet（全月 30 个日期分区），其余 7 张台账/气象/知识库表转为 Parquet 存入 `data/warehouse/`；建立 SQL 查询视图（如 DuckDB），支持按时间、格点、线路、雷电流查询（列裁剪与下推）。
  2. **复算对账与 4 引擎性能对比**：从 Parquet 用 SQL 重算 15 min 格点场，与 M1 格点场逐帧完全一致（总入格次数严格为 `372,914`）；固定 4 线程、3 次取中位数，实测对比 pandas 压缩 CSV、pandas Parquet、DuckDB Parquet、Polars Parquet 聚合耗时（报告中须写明数据规模、硬件与线程数）。
  3. **10× / 50× 放大压测**：将落雷明细复制放大至 10×（3,787,410 行）与 50×（18,937,050 行），记录建表与聚合耗时并核对结果一致（放大数据**仅用于压测，严禁参与建模**）。
  4. **15 min 微批流式语义模拟**：以 `2026-06-15`（入格 12,076 点，按分钟到达约 566 个微批）为例，按事件时间开 15 min 滚动窗口，验证水位线规则下与批处理结果完全一致；注入 1 条迟到事件验证被水位线丢弃，并如实说明此项验证语义而非生产集群。
  5. **质量门 G1–G5 与血缘**：实现并记录 5 道质量门（G1 文件完整性、G2 规模范围与入格率 98.46%、G3 对账一致 372,914、G4 时间划分纪律、G5 输出可复现），输出“原始 CSV → 校验清洗 → Parquet → 视图/聚合 → 模型/大屏输入”血缘说明或血缘图。
- **任务书必交产物**：`scripts/etl_parquet_duckdb.py`、`results/bigdata_perf.md`、`results/data_quality.json`、`results/lineage.md`（或血缘图）。

---

### 5.3 M3 风险预测与评估（负责人：C）

- **模块定位**：预测算法核心，对三条产品线独立建模、科学评估与概率校准，产出供 M4/M5/M6 消费的真实格点概率场。
- **核心任务**：
  1. **三产品线标签与独立训练**：从 15 min 落雷场重建 `1h_x_24`（24 头）、`3h_x_8`（8 头）、`1h_3h`（2 头）标签（丢弃末尾不足 96 帧，可用 2,784 帧）；**三条产品线分别训练、分别选阈值、分别校准、分别报告**，不合并为单一多任务模型（具体模型族由 C 自主选择）。
  2. **防泄漏特征与严格时间切分**：特征只能使用起报时刻之前已知信息（至少覆盖近 15m/1h/3h/6h 落雷次数、上一帧最大雷电流、3×3 与 5×5 邻域、全域活跃格比例、10 km 邻域 1 h 累计、气象 5 要素及显式缺测处理、海陆掩膜、归一化行列与距中心距离）；严格按时间顺序切分 `train / val / test`（绝不随机打乱，`test` 不参与调参/特征选择/选阈值/校准拟合），并分析验证期静稳期（正样本率约 1%）对阈值迁移的影响。
  3. **指标核对、阈值选择与概率校准**：从混淆矩阵手算 `POD / FAR / CSI / HSS` 与脚本核对（同时报告精确率 / PR-AUC / Brier / ECE）；在 `val` 扫描最优阈值 $\tau^* = \arg\max_\tau \text{CSI}_{\text{val}}(\tau)$，`test` 仅报告 $M_{\text{test}}(\tau^*)$；绘制可靠性图并**至少比较 2 种校准方法**（仅在 `val` 拟合、`test` 评估，验证校准不改排序能力）。
  4. **受控消融实验与模型卡**：至少完成 **1 组“只改一个主要变量”的对照实验**（窗长 / 特征 / 模型族 / 损失 / 采样之一），至少 **2 个随机种子或分时段复验**并给出均值与波动范围；编写模型卡（数据版本、特征、切分、超参、阈值、各段指标、校准、已知限制）；并按契约导出预测概率至 `data/predictions/`。
  5. **可选扩展（自主决定是否选做）**：深度学习结构模块验证（2 层 4 头因果 Transformer、Swin 移位窗口与 patch merging、4 专家 top-2 MoE）及同切分单变量多损失对照（BCE / 加权 BCE / Focal / Tversky+BCE / Dice 等），如实报告结果即可。
- **任务书必交产物**：`scripts/02_train_model.py`、`scripts/03_train_experiment.py`、`notebooks/02_predict_eval.ipynb`、`results/metrics.json`、`results/ablation.md`、`results/eval_report.md`、`results/model_card.md`、`figures/calibration/`。

---

### 5.4 M4 线路风险与态势大屏（负责人：A）

- **模块定位**：业务转化与 1920×1080 一屏总览界面，把格点概率转化为线路巡检排序，并实现预测热力、实况落雷、校验与回放的同屏交互。
- **核心任务**：
  1. **线路风险转化与敏感性分析**：按杆塔 `cell_id` 取未平滑原始格点概率，使用官方公式计算风险分、红/橙/黄/蓝等级与暴露杆塔数（可直接复用 `thunder.risk_rules`）；完成至少 4 维敏感性分析（线路均值 vs Top-k 均值、暴露阈值 0.20/0.35/0.50、历史易雷击系数开关、严重度系数变化对红/橙线路数影响）；做红/橙告警命中率教学诊断，输出一页风险简报（表述为“线路走廊风险排序与优先巡检”，严禁塔级定位）。
  2. **1920×1080 大屏版式与缩放适配**：包含顶栏（标题、口径、状态、三产品线切换、起报时刻、实时/回放模式）、KPI 条（最大概率、热点格、红/橙线路数、暴露杆塔数、实况落雷）、左栏（态势总览、等级分布、可点击高亮的重点线路排行）、主体中央 2 km 地图、右栏（显示参数阈值/透明度/平滑 σ/自动播放、预测校验 HIT/FA/MISS 与 POD/FAR/CSI、口径说明）、底部 96 帧时间轴；1920×1080 严格一屏不滚动（`scrollHeight <= innerHeight + 2px`），1366×768 与 2560×1440 用 `transform: scale()` 等比缩放不重排（前端框架与图表离线库由 A 自主选择）。
  3. **5 图层同屏与双模运行**：地图必须上北下南并带“北 ↑”标识，严禁真实底图；热力层默认高斯平滑 `σ=1.2`（0–3 可调，仅用于显示，绝不改变校验与风险分）；实况落雷按正/负闪分色、点径随电流变化、点击显详情；热力 / 线路 / 重点线路 / 风险塔 / 实况落雷 5 图层独立开关互不遮挡；支持双击离线打开 `dashboard/index.html` 浏览演示日 96 帧，联网后对接 `/api/frames/{frame_idx}` 按帧取数、通过 `?live=1` 对接 `/api/realtime/stream` 回放，并可按需接入 `/api/agent/chat` 智能体交互。
- **任务书必交产物**：`scripts/04_line_risk.py`、`results/line_risk_sensitivity.md`、`results/line_risk_brief.md`、`dashboard/index.html`（可离线打开）、`dashboard/build_dashboard_data.py`、大屏截图、`reports/dashboard_design.md`。

---

### 5.5 M5 实时回放与流式链路（负责人：B）

- **模块定位**：基于历史事件时间构造实时流式回放，驱动大屏同步刷新预测热力与实况落雷，并验证批流窗口一致性。
- **核心任务**：
  1. **历史回放硬语义**：全程保留原始历史事件时间（如 `2026-06-15`），**严禁改写为当前系统时间**，另记录实际回放时刻 `replay_ts`；大屏须标明“历史回放”模式、进度百分比与结束提示。
  2. **Kafka + Flink 目标链路（具备容器/环境时优先实现）**：回放 Producer 按事件时间与可配置倍速写入 `lightning-events` 与 `risk-predictions`（至少一次 + `event_id` 幂等键）；Flink SQL 按 `event_time` 设 15 min 水位线与 15 min `TUMBLE` 滚动窗口，按 `window_start, cell_id` 聚合 `count` 与 `max(abs(current_ka))` 写入 `lightning-windows`；网关消费装配 65×71 帧并与预测帧对齐后通过 SSE 推送（接入 `/api/realtime/stream`）；验证与 M2 离线批处理逐窗一致、迟到事件 watermark 丢弃、重启 checkpoint 恢复，并记录吞吐、延迟与背压。
  3. **本地 SSE 降级方案（无 Kafka/Flink 环境时）**：由 `realtime/replay_gateway.py` 读取历史 96 帧按 `speed / start / loop` 参数逐帧 SSE 推送；大屏 `?live=1` 进入回放模式并禁用滑块；须在页面与报告中明确标注“仅验证历史回放与显示链路，不含 Kafka/Flink 窗口聚合与容错”。
- **任务书必交产物**：`realtime/replay_producer.py`、`realtime/flink_sql/`（有环境时）、`realtime/replay_gateway.py`、运行日志与截图、`results/realtime_report.md`。

---

### 5.6 M6 雷电智能体（负责人：C）

- **模块定位**：基于工具循环的智能研判体，实现“规划 → 工具调用 → 观察 → 再规划”多轮闭环，保证数值全来自工具、措施带出处、超范围拒答。
- **核心任务**：
  1. **7 个受控纯 Python 工具封装**：
     - `query_lightning`：实况落雷查询（支持按线路走廊过滤，单次跨度 ≤24 h，区间 `[start, end)`，缺省 `end = start + 1 h`）；
     - `query_grid_probability`：全域 / 走廊 / 单格点概率统计与热点；
     - `assess_line_risk`：单线路风险分、等级、暴露杆塔与口径提示（复用与 M4 一致的公式）；
     - `rank_risk_lines`：重点线路风险排行与红/橙/黄/蓝等级分布；
     - `search_measures`：检索防雷措施与规程索引，逐条保留 `measure_id` 与 `citation`；
     - `get_data_capabilities`：返回已注册产品、可用时段、支持与不支持范围；
     - `build_report`：生成固定五段式预警报告（概况、风险研判、重点线路、措施建议、说明与 `[E1]–[E5]` 证据编号映射）。
     - 所有工具统一返回 `{ok, tool, query, data, sources, caveats, summary}`，时间向下对齐 15 min 并返回 `requested_time` 与 `frame_time`，非法入参抛 `ToolInputError` 转结构化错误不露堆栈。
  2. **LangGraph 循环编排与双规划器**：构建 `StateGraph(AgentState)` 实现 `agent ↔ tools` 条件边循环，白名单执行工具并记录每轮 `trace`（轮次、工具、参数、结果、耗时），`max_iterations`（默认 6）防死循环；提供真实 `OpenAIPlanner`（通过环境变量读取外部 OpenAI 兼容端点，严禁硬编码密钥）与离线兜底 `RulePlanner`（仅验证图结构、闭环与上限，不得表述为大模型推理结果）；同时接入 `POST /api/agent/chat` 供前端联调。
  3. **AQ1–AQ9 演示问句与护栏评测**：覆盖单线风险（AQ1）、重点排行（AQ2）、全域+走廊落雷（AQ3）、3 轮工具循环联合研判（AQ4：`query_lightning → assess_line_risk → query_grid_probability`）、防雷措施带出处（AQ5）、五段式报告（AQ6）、带电作业拒答（AQ7）、未来 24 h 巡检时段拒答（AQ8）、缺起报时刻追问（AQ9），并验证 `max_iterations` 循环终止与异常入参护栏。
- **任务书必交产物**：`scripts/agent_tools.py`、`scripts/lightning_agent.py`、`results/agent_trace.json`、`results/risk_report.md`、`results/agent_eval.md`。

---

### 5.7 联调与答辩前必检反例（任务书第八节）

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
