# M6 雷电研判多智能体（Multi-Agent）与企业级持久化记忆重构设计方案

- **日期**：2027-01-02（修订版 v2：强化企业级四层持久化记忆、多 Agent 单向因果 DAG 调用合理性治理、公共基础资料底座下沉，并剥离预留 RAG 知识库接口）
- **适用仓库**：`d:/thunder/thunder`（10 kV 配电网雷电风险预测与智能研判系统 1.1.0+）
- **设计状态**：待最终确认（确认后立即按实施计划进入代码开发）

---

## 1. 背景、痛点诊断与设计初衷（Intent & Why）

### 1.1 现有实现为什么像“木讷的机器”？
通过对现有代码（`src/thunder/agent/{context,policy,graph,planners,tools,state}.py` 与 `src/thunder/application/evidence.py`）的审计，当前 M6 智能体存在 **5 处结构性束缚**：

1. **入口被正则表达式硬锁死（`context.py`）**：意图分类、时间提取与线路识别强依赖硬编码正则。一句话出现两条线路（如“对比 FDR-05 和 FDR-07”）、日常元对话（“你是谁”“接入大模型了吗”）或非标准口语表达时，在入口直接被拒停或机械归类。
2. **伪多 Agent 子图（`graph.py` & `policy.py`）**：现有 `obs`、`risk`、`report` 三个子图内部**没有任何大模型推理能力**，仅是带工具白名单的 `asyncio.gather` 包装器；且 `policy.authorize()` 强迫工具参数与前置正则算出的死参数 100% 一致，大模型零自主规划权。
3. **出口被封嘴，纯模板填空（`graph.py:_verify` & `evidence.py:render`）**：即便开启 `PLANNER=llm` 接入了 DeepSeek，大模型也只被允许输出 `{"action":"finish","refs":["T1"]}` 控制码，最终呈现给用户的每一个汉字均由 Python `f-string` 硬拼，缺乏自然对话感、逻辑对比与重点提炼。
4. **“失忆式”短期状态，无真正持久化记忆（`state.py:Resolution.complete`）**：旧版不仅主动丢弃每轮查询结果中的关键实体（导致“排第一那条线”“刚才那几条红线”无法指代），且无长对话情景压缩、无跨会话持久化用户偏好与历史研判记忆，关掉会话后大模型即“彻底失忆”。
5. **底层高价值业务资料闲置（`queries.py`）**：后端 `Queries` 已实现小时气象（`getWeather`）、历史雷击故障档案（`getLineFaults`）、线路风险时序走势（`getLineTrend`）、多预报头走势（`getLeads`）、事后预测校验（`verifyForecast`），却未开放给智能体。

### 1.2 重构目标
在坚守配网工程**“零数值幻觉、严守 2 km 物理与安全合规边界、全链路证据可倒查”**核心底线的前提下，构建一套具备**企业级四层持久化记忆**与**严密因果调用治理（Causal DAG）**的真·多智能体协同研判系统，并为后续独立建设 RAG 规程知识库预留清晰可插拔接口。

---

## 2. 目标、非目标与反目标（Goals, Non-Goals & Anti-Goals）

### 2.1 核心目标（Goals）
1. **职责正交、调用合理的主子多 Agent 编排**：
   - 将静态基础资料（线路杆塔台账、历史故障档案、结构化措施与规程索引表）下沉为**按需授权的公共基础资料工具底座**（避免只让报告智能体垄断资料查询，也避免为查静态表而跨 Agent 空耗大模型调用）；
   - 按“**客观感知 → 风险推演 → 运维处置与成文**”业务因果链构建 3 个自治 ReAct 子智能体（`ObservationAgent`、`RiskAssessmentAgent`、`ActionAndReportAgent`），严格执行**自适应按需唤醒、单向有向无环（DAG）协查、共享账本去重与强制调用理由（`rationale`）审计**。
2. **企业级四层持久化记忆系统（SQLite WAL ACID 落盘）**：
   - 通过数据库迁移 `002.sql` 构建 **L1 短期工作检查点 + L2 版本绑定实体黑板 + L3 持久化情景摘要（`memory_episodes`，支持长对话不丢前文与跨会话历史研判回溯）+ L4 跨会话长期语义/偏好记忆（`memory_long_term`，支持重点关注线路清单、汇报偏好、现场运维备注的自动提炼、冲突覆盖更新与手动查看/遗忘 API）**。
3. **自然语言、相对时空与对象指代解析**：支持自由口语提问、多线路/多时段对比、相对时间推算（“前两小时”“往后推 3 小时”“昨天同一时刻”）与结果实体指代（“刚才排第一的那条线”“所有红色预警线路”）。
4. **有理有据的自然表达 + 确定性零幻觉门禁**：回答由合成官按语境自然撰写（「核心结论 → 多维数据依据 `[E*]` → 措施与规程出处 `[M*/R*]`」），输出前经毫秒级 Python 事实账本核验器校验，发现数值/颜色等级/出处/红线偏差自动触发 1 次定向修正。
5. **顾问式分级边界护栏**：纯越界问题严格返回 `refused` 并讲清物理原理与替代问法；“合法查询 + 越界诉求”混合句自动剥离拒答越界部分、保留执行合法查询。
6. **SSE 实时协作流、记忆可视化抽屉与前端富文本升级**：新增 `POST /api/chat/stream` 与记忆管理接口（`GET /api/memories`、`DELETE /api/memories/{memory_id}`），前端升级安全 Markdown 表格、可点查 `[E*]/[M*]/[R*]` 角标、多 Agent 协作与调用理由时间轴、`🧠 记忆库` 抽屉及智能追问芯片。
7. **双轨无缝兼容**：完整保留离线 `PLANNER=rule` 引擎与旧 `scripts/agent_tools.py` 7 工具门面，确保无网环境下既有单测与回归套件 100% 通过。

### 2.2 非目标（Non-Goals — 明确边界）
- **本次跳过 RAG 与向量/BM25 知识库建设**：防雷措施与规程索引继续采用现有确定性结构化表查询（`findMeasures` + `getRegulation`），仅抽象出标准 `KnowledgePort` 接口，留待下一阶段专门设计实施 RAG 与知识库。
- 不修改或重训 B 侧离线预测模型与 `artifacts/202606-v1`、`artifacts/202606-v2` 发布包格式。
- 不引入外部重型中间件；所有记忆持久化均基于本地 SQLite WAL（`agent_store.sqlite3`）实现单机开箱即用与在线热备份兼容。

### 2.3 反目标（Anti-Goals — 红线禁令）
- **严禁大模型心算或编造业务事实**：任何风险分、落雷次数、电流幅值、概率值、风险等级、措施号与规程号必须 100% 源自本轮 `FactLedger`。
- **严禁长期记忆污染实时事实（Fact-Memory Firewall）**：绝不允许把某历史时刻的预测风险分写入长期记忆充当永久静态事实；长期记忆仅存用户关注偏好、运维备注与带明确时间戳/版本号的历史研判索引。
- **严禁无因果逻辑的乱调、陪跑与环路调用**：简单单域问题禁止唤醒无关子 Agent；禁止上游客观实况智能体反向调用下游预测或报告智能体；禁止绕过共享账本重复查询同一参数。
- **严禁偷用宿主机系统时钟**（`2027-*` 绝不可混入 `2026-06` 样本空间），**严禁 `llm` 失败时静默降级为 `rule`**，**严禁未核验草稿数字提前外泄上屏**。

---

## 3. 多智能体职责重塑与调用合理性治理（Multi-Agent Architecture & Call Rationality）

### 3.1 为什么“基础资料查询”不能锁死在报告智能体里？
系统中的**基础资料**包括三部分：① **电网台账资料**（线路长度、电压、杆塔数与走廊网格分布）；② **历史雷击故障档案**（`faults` 表）；③ **结构化防雷措施与规程索引表**（`measures_library` 与 `regulations_index`）。
- 在真实业务中，**实况复盘**需要查台账确认走廊覆盖网格，**风险推演**需要查台账与历史故障档案解释“为什么某线历史易雷击系数高达 1.12”，**日常防雷咨询**（不生成五段式报告）需要查措施与规程，**五段式报告编制**则需要汇总上述全部资料。
- 若由“报告智能体”垄断资料查询，上游风险智能体为了看一眼线路故障老底还得反过来调用下游写报告的智能体，**既造成因果倒挂，又白白多耗费一次大模型推理往返**。
- **架构解法**：将静态基础资料封装为**“公共基础资料只读工具底座（Shared Reference Tools）”**，按职责最小集直接授权给对应的专业子智能体毫秒级直查；同时预留 `KnowledgePort` 接口供未来挂载独立 RAG 检索引擎。

### 3.2 主子智能体拓扑与单向因果 DAG

```mermaid
flowchart TB
    User(["用户提问 + 大屏上下文"]) --> MemIn["1. 企业级四层记忆装载 (L1工作流 + L2实体黑板 + L3情景召回 + L4长期偏好)"]
    MemIn --> Orch["2. 主控智能体 前半场 (Orchestrator: 语义/指代/相对时间消解 · 护栏分级 · 弹性按需派单)"]

    Orch -->|"缺参追问 / 窗口协商 / 元对话 / 纯越界拒答"| Synth["5. 主控智能体 后半场 (Synthesizer: 自然语言汇总撰写 · 证据角标 · 追问芯片)"]
    Orch -->|"按问题复杂度唤醒 1~3 个对口专家 (附显式 rationale)"| Hub["3. 专家并行与单向 DAG 调度中心 (带 FactLedger 查重去重)"]

    subgraph Specialists["三大垂直领域子智能体 (独立 ReAct 循环, 单专家 <= 3 步) + 公共基础资料底座"]
        direction TB
        Obs["子 Agent 1: 实况与气象监测智能体 (ObservationAgent - 上游客观感知层)"]
        Risk["子 Agent 2: 预测与风险推演智能体 (RiskAssessmentAgent - 中游量化归因层)"]
        Act["子 Agent 3: 运维处置与报告智能体 (ActionAndReportAgent - 下游对策成文层)"]
        RefBase[("公共基础资料工具底座: 线路杆塔台账 / 历史故障档案 / 措施与规程索引表 (预留 KnowledgePort)")]

        Act -.->|"合法单向协查①: 缺当前风险定级时"| Risk
        Act -.->|"合法单向协查②: 缺近期实况背景时"| Obs
        Risk -.->|"合法单向协查③: 风险归因需核对起报前实况/气象时"| Obs

        Obs --- RefBase
        Risk --- RefBase
        Act --- RefBase
    end

    Hub --> Specialists
    Specialists --> Gate["4. 完备性评估门 (汇总入 FactLedger · 最多 2 波纵向联动)"]
    Gate -->|"第1波定出风险等级 -> 第2波按等级匹配处置方案"| Hub
    Gate -->|"证据完备"| Synth

    Synth --> Audit["6. 确定性事实账本核验门禁 (<3ms 校验数值/颜色定级/M*R*编号/红线词, 偏差触发 1 次自愈)"]
    Audit --> Commit["7. 同事务原子落盘 (消息 + 轨迹 + L2黑板 + L3情景摘要 + L4长期记忆提炼)"]
    Commit --> Out(["SSE 流式 / 同步响应输出"])
```

### 3.3 多 Agent 调用合理性的“五大硬核治理准则”

| 准则 | 工程约束机制 | 解决的不合理乱象 |
|---|---|---|
| **1. 复杂度弹性按需唤醒** | 总控按意图最小集派单：① 单域问题（如“查 12:45 线路排行”）**仅唤醒 1 个专家**（`RiskAssessmentAgent`）；② 多域独立问题（如“查前2h落雷气象 + 评估未来3h风险”）**并行唤醒** `Observation` ∥ `Risk`；③ 结果依赖问题（如“评估风险并给对应等级措施”）分 2 波按序唤醒或单向协查。 | 杜绝“问一句简单排行却把 3 个专家全叫起来开会陪跑”的延迟与算力浪费。 |
| **2. 严格单向因果 DAG（禁逆向、禁环路）** | 代码级硬编码协查路由矩阵 `ALLOWED_PEER_EDGES = {"action_report": {"forecast_risk", "obs_env"}, "forecast_risk": {"obs_env"}, "obs_env": set()}`，且被协查专家运行于 `consultation_depth = 1`（剥离协查工具与报告生成工具）。 | 客观历史实况绝不会荒谬地去调用预测或报告专家；图结构在数学上严格为 DAG，**0 死循环可能**。 |
| **3. 共享账本指纹去重（先查账本再派活）** | `FactLedger` 维护规范化签名索引 `signature = (tool_name, canonical_json(args))`。无论纵向第 2 波还是横向协查，命中同版同参数已查证据时直接返回既有 `[E*]` 引用，不重复调库或重复唤醒专家。 | 杜绝风险专家查完单线详情、报告/处置专家又重复查一遍相同接口的冗余调用。 |
| **4. 静态查表走工具，动态推演才跨 Agent** | 线路台账、历史故障档案、结构化措施表直接作为只读工具按权限挂给专家直调（< 2 ms）；仅当需要另一领域的**时空动态聚合与专业判断**（如实况风暴加气象综合态势、多线风险动态定级）时才允许调用 `consult_peer_specialist`（单轮上限 2 次）。 | 杜绝为了读一条静态字典数据而发起耗时 2 秒的大模型跨 Agent 通信。 |
| **5. 强制调用理由审计（`rationale` 必填）** | 总控 `SpecialistTask` 与同级 `consult_peer_specialist` 均强制要求非空字段 `rationale: str`（写明“为何需要该专家、当前缺哪项证据”），落盘至 `TraceStep` 并在前端协作时间轴公开展示。 | 让每一次多 Agent 调度都有清晰的业务因果解释，方便调试、答辩演示与质量审计。 |

---

## 4. 企业级四层持久化上下文记忆设计（Enterprise Persistent Memory）

### 4.1 四层记忆架构全景与 SQLite 持久化模型（`migrations/002.sql`）

利用仓库原生的 `AgentStore` 自动编号迁移机制（迁移前自动备份原库），新增 `src/thunder/storage/migrations/002.sql`，构建跨进程重启、跨会话持久化的 **四层企业级记忆体系**：

| 层级 | 记忆名称 | 作用域与生命周期 | 存储载体（SQLite WAL） | 核心存储内容与职责 |
|---|---|---|---|---|
| **L1** | **短期工作与检查点记忆**<br>（Working Turn Memory） | 当前 `session_id`（进程重启不丢） | `messages` + `sessions.state_json.anchors` | 最近 6 轮精确对话对、当前有效时间锚点（`time_anchor`）、预报窗口（`product/head`）、最近实况窗、待确认协商项（`pending_negotiation`）。 |
| **L2** | **版本绑定结果实体黑板**<br>（Version-Pinned Blackboard） | 当前 `session_id` + 当前 `data_version` | `sessions.state_json.blackboard` | 由 Python 从当轮已核验 `FactLedger` **确定性提取**的榜首线路、末位线路、`lines_by_level`（红/橙/黄/蓝列表）、`focus_lines`、`hot_cells`、`last_report_id`。**数据切版时自动清空失效**，支撑精准指代消解。 |
| **L3** | **渐进式情景摘要记忆**<br>（Episodic Summary Store） | 单会话超长回溯 + **跨会话历史研判召回** | **新增表 `memory_episodes`** | 当单会话超过 6 轮时自动将早期轮次压缩为结构化情景片段（含 `session_id, principal_id, turn_start, turn_end, line_ids_json, time_anchor, data_version, summary_text, trace_id, created_at`）；新会话问“上次排查 FDR-05 结论是什么”时可跨会话检索召回。 |
| **L4** | **长期语义与操作员偏好记忆**<br>（Long-Term Persistent Memory） | **跨会话持久有效**（`principal_id`，默认 `"default"` 或请求头 `X-Operator-Id`） | **新增表 `memory_long_term`** | 持久化存储三类高价值长期记忆：<br>① `watchlist`（重点关注线路/区域，如“我主要盯 FDR-05 和 FDR-07”）；<br>② `preference`（汇报风格与默认习惯，如“优先用表格对比、默认看 1h 预报”）；<br>③ `domain_note`（人工运维备注，如“FDR-05 东段刚完成接地整改”）。 |

### 4.2 `002.sql` 核心表结构设计

```sql
CREATE TABLE memory_episodes (
    episode_id TEXT PRIMARY KEY,
    principal_id TEXT NOT NULL DEFAULT 'default',
    session_id TEXT NOT NULL REFERENCES sessions(session_id),
    turn_start INTEGER NOT NULL,
    turn_end INTEGER NOT NULL,
    data_version TEXT NOT NULL,
    time_anchor TEXT,
    line_ids_json TEXT NOT NULL DEFAULT '[]',
    summary_text TEXT NOT NULL,
    source_trace_id TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX idx_episodes_principal_created ON memory_episodes(principal_id, created_at DESC);

CREATE TABLE memory_long_term (
    memory_id TEXT PRIMARY KEY,
    principal_id TEXT NOT NULL DEFAULT 'default',
    kind TEXT NOT NULL CHECK (kind IN ('watchlist', 'preference', 'domain_note')),
    topic_key TEXT NOT NULL,
    content TEXT NOT NULL,
    line_ids_json TEXT NOT NULL DEFAULT '[]',
    importance INTEGER NOT NULL DEFAULT 3 CHECK (importance BETWEEN 1 AND 5),
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'superseded', 'deleted')),
    superseded_by TEXT REFERENCES memory_long_term(memory_id),
    source_session_id TEXT NOT NULL,
    source_trace_id TEXT NOT NULL,
    hit_count INTEGER NOT NULL DEFAULT 0,
    last_accessed_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE UNIQUE INDEX idx_ltm_active_topic ON memory_long_term(principal_id, kind, topic_key) WHERE status='active';
CREATE INDEX idx_ltm_principal_active ON memory_long_term(principal_id, status, importance DESC, updated_at DESC);

INSERT INTO schema_migrations(version) VALUES (2);
PRAGMA user_version=2;
```

### 4.3 企业级记忆治理五大机制（Memory Governance & Hygiene）

1. **记忆提炼与同主题冲突自动演进（Upsert & Supersede Chain）**：
   - 每轮问答合成阶段（或由轻量记忆提取结构化字段 `memory_ops` 随合成/总控一并产出，零额外串行 LLM 开销！），识别用户显式声明的关注线路、汇报偏好或现场备注，生成规范化 `topic_key`（例如 `watchlist:primary_lines`、`preference:response_format`、`note:FDR-05:grounding`）。
   - 写入时若同一 `(principal_id, kind, topic_key)` 已存在 `status='active'` 的旧记录，在同一 SQLite 事务内将旧记录更新为 `status='superseded', superseded_by=new_id`，再插入新记录（由部分唯一索引 `WHERE status='active'` 从数据库层硬性保证**同一主题永远不会并存两条互相矛盾的生效记忆**）。
2. **动态事实防火墙（Fact-Memory Firewall）**：
   - 写入校验器硬性拦截任何试图将瞬态计算指标（如“FDR-05 风险分 0.6772”“落雷 3101 次”）写入 `memory_long_term` 的操作。
   - L3 `memory_episodes` 跨会话召回注入总控/合成官时，强制包裹在 `<historical_episode data_version="..." recorded_at="...">` 标签内，提示词与账本核验器共同约束：**历史情景仅供上下文脉络对比，回答当轮实时风险/实况必须以当轮工具 `FactLedger` 为准**。
3. **相关性门控按需召回（Relevance-Scoped Recall & Token Budget）**：
   - 每次请求开始装载记忆时，并非全表塞入 Prompt，而是按 `status='active'` 筛选后，结合当前问题提及的 `FDR-xx` 线路匹配度 + `importance` + 最近更新时间加权排序，最多召回 **Top 6 条长期记忆 + Top 3 条相关历史情景摘要（严格控制总注入 ≤ 600 tokens）**，并在提交时更新命中记忆的 `hit_count` 与 `last_accessed_at`。
4. **隐私脱敏与 ACID 同事务一致性**：
   - 所有记忆写入前强制通过 `scrub_sensitive()` 过滤密钥（`sk-*`、`api_key`）、密码与宿主机绝对路径；
   - L1/L2/L3/L4 的更新全部收束在 `AgentStore.commit()` 的**同一个 `BEGIN IMMEDIATE` 事务提交点**内：若客户端中途断连或请求超时回滚，所有记忆表保持零脏写。
5. **透明可观测与可遗忘权（Memory Transparency & Right-to-be-Forgotten）**：
   - 新增查询接口 `GET /api/memories`（返回当前生效的 L4 长期记忆列表与近期 L3 情景摘要）与软删除接口 `DELETE /api/memories/{memory_id}`（标记 `status='deleted'`）；
   - 前端智能研判面板顶部增加 **`🧠 记忆库`** 入口，用户可直观看到大模型持久记住了哪些偏好、关注线路与历史研判摘要，并可随时一键删除单条记忆。

---

## 5. 专家工具集与公共基础资料底座规范（Tools v2 — 预留 RAG 接口）

工具定义于 `src/thunder/agent/multi/tools_v2.py`（同时完整保留 `src/thunder/agent/tools.py` 与 `scripts/agent_tools.py` 原 7 工具兼容 `rule` 模式）：

| 类别 | 工具名称 | 授权使用的智能体 | 核心入参与能力说明 | 底层映射 |
|---|---|---|---|---|
| **系统目录** | `inspect_system_capabilities` | 总控 / 通用 | 自检数据模式（`release`/`csv`）、版本号、可用产品与起报帧范围、能力边界 | `getCapabilities` + `getMeta` |
| **公共基础资料底座** | `lookup_line_profile` | `Observation` / `Risk` / `ActionReport` | `line_ids?: list[str]`：**新增**，毫秒级查阅 1~10 条线路静态台账（电压、长度、总塔数、覆盖网格走廊集合、静态历史故障计数与加权系数） | `getMeta` + `atlas` |
| **公共基础资料底座** | `query_line_fault_history` | `Observation` / `Risk` / `ActionReport` | `line_ids: list[str]`：**新增**，批量查询线路历史雷击故障明细（时间、故障类型、措施分类、停电时长、影响户数） | `getLineFaults` |
| **公共基础资料底座（预留 RAG 插槽）** | `lookup_measures_and_regulations` | `Risk` / `ActionReport` | `query?, risk_level?, line_id?, reg_id?, top_k=5`：通过 `KnowledgePort` 接口调用**现有确定性结构化表查询**（10 kV 硬性剔除 `M006`，自动附带关联 `R001~R008` 规程索引详情；**本次不做 BM25/向量 RAG，后续可直接替换 `KnowledgePort` 实现**） | `findMeasures` + `getRegulation` |
| **实况与气象专属** | `query_lightning_activity` | `ObservationAgent` | `start_time, end_time?, line_id?, cell_id?, polarity="all", min_abs_ka=0, top_n=10`：全域/走廊/单格落雷统计、热点格，支持**正/负闪极性与强雷电流幅值过滤** | `getObservations` |
| **实况与气象专属** | `query_corridor_weather` | `ObservationAgent` | `start_time, end_time, line_id?, cell_id?`：**新增**，单格或整条线路走廊覆盖网格的小时气象 5 要素均值/极值与**显式缺测比例**（100% 缺测返回 `null`，绝不补 0） | `getWeather` |
| **预测与风险专属** | `query_grid_forecast` | `RiskAssessmentAgent` | `time, product="near", head=1, line_id?, cell_id?, top_n=10`：全域/走廊/单格校准后未平滑概率与热点格 | `getGridStats` |
| **预测与风险专属** | `assess_lines_risk` | `RiskAssessmentAgent` | `line_ids: list[str], time, product="near", head=1`：**支持单线深剖或多线同帧批量横向对比**（原分、展示分、等级、暴露塔数、各格权重贡献） | `getLineDetail` |
| **预测与风险专属** | `rank_all_lines` | `RiskAssessmentAgent` | `time, product="near", head=1, top_n=10`：全网 10 线完整排序与红/橙/黄/蓝分布 | `getLines` |
| **预测与风险专属** | `query_risk_trajectory` | `RiskAssessmentAgent` | `line_id, start_time, end_time?, product="near", head=1, mode="frames"\|"leads"`：**新增**，查某线连续多帧风险升降走势，或单帧下未来多预报头峰值概览（不倾倒 24h 逐时明细表） | `getLineTrend` / `getLeads` |
| **预测与风险专属** | `diagnose_forecast_verification` | `RiskAssessmentAgent` | `time, product="near", head=1`：**新增**，复盘历史帧官方阈值下的 TP/FP/FN 与 POD/FAR/CSI（标注仅作事后复盘） | `verifyForecast` |
| **处置与报告专属** | `compile_warning_report` | `ActionAndReportAgent` | `time, product="near", head=1, top_n=5`：仅限用户明确请求生成报告时调用；底层复用 `prepare_report()` 生成带 `[E1]~[E5]` 的不可变五段式报告快照 | `prepare_report` |
| **单向 DAG 协查** | `consult_peer_specialist` | 仅 `ActionReport` 与 `Risk`（`depth==0`） | `target_specialist, rationale, question, line_ids?, time?`：严格受 `ALLOWED_PEER_EDGES` 单向 DAG 与 `FactLedger` 去重保护，单轮上限 2 次 | 内部子图调度 |

---

## 6. 自然语言合成、确定性防幻觉核验与分级边界护栏

1. **自然表达与防幻觉自愈闭环**：
   - `SynthesizerAgent` 结合用户问题、已召回的 L3/L4 持久记忆（例如自动优先突出用户 `watchlist` 关注的线路，按用户 `preference` 偏好的表格/详略度排版）以及当轮 `FactLedger` 撰写自然专业的 Markdown 回答，并提取当轮新增/更新的 `memory_ops` 与 2~3 个下一步 `suggestions` 芯片。
   - `DeterministicAuditGuard` 在毫秒级扫描核验：① 所有 `[E\d+]`、`M0\d{2}`、`R0\d{2}` 真实性及 `M006` 禁用；② 线路风险等级与未舍入原分一致性（如 `0.49996` 展示 `0.5000` 仍必须定为橙色，误写红色即拦截）；③ 禁言红线断言（跳闸概率数值化、单塔必遭雷击、许可带电作业）；④ 混合句中越界子诉求是否已明确拒答。若违规自动带差异清单打回重修 1 次，仍失败则回退 `FactLedger` 结构化安全摘要。
2. **顾问式分级边界护栏**：
   - **纯越界请求**：登记能力事实后返回 `status="refused"`，用自然语言讲透 2 km × 2 km 网格物理分辨率与走廊加权分含义，并给出一键安全替代追问；
   - **“合法查询 + 越界诉求”混合句**：剥离拒答越界子诉求，同时正常派发专家执行合法查询；
   - **元对话 / 记忆交互**：问“你是谁 / 你记住了我哪些偏好”时自然作答并如实展示当前模型、数据版本与活跃记忆。

---

## 7. 接口扩展、SSE 安全流式协议与前端升级

1. **新增/扩展 HTTP 接口（同步更新 `openapi.json` 与单行 `dashboard/src/api.d.ts`）**：
   - `POST /api/chat`（保留同步接口，扩展 `board_hint`、`suggestions`、`agents_invoked`、`memories_used`）；
   - `POST /api/chat/stream`（`operation_id: chatStream`，仅在前端 `meta.planner === "llm"` 时启用，保持 `rule` 模式 `test_server_e2e.py` 零改动通过）：实时推送 `agent_status`（含派单 `rationale` 与 `🤝` 单向协查动态）、`tool_step`，并在通过 `DeterministicAuditGuard` 核验后推送 `answer_chunk` 与原子提交后的 `done` 事件；
   - `GET /api/memories`（`operation_id: listMemories`）与 `DELETE /api/memories/{memory_id}`（`operation_id: deleteMemory`）：按 `X-Session-Id` / 可选 `X-Operator-Id`（默认 `"default"`）查看与管理持久化的 L4 长期记忆及近期 L3 情景摘要。
2. **前端问答面板升级（`Assistant.vue` / `ToolEvidence.vue` / `useAssistant.ts`）**：
   - 顶部新增 **`🧠 记忆库`** 切换视图（展示已持久化的关注线路、汇报偏好、运维备注与历史情景摘要，支持一键遗忘删除）；
   - 对话流实时显示多 Agent 协作进度与调用理由（`rationale`）、防 XSS 安全 Markdown 表格渲染、可点击联动展开证据的 `[E*]/[M*]/[R*]` 胶囊角标，以及底部一键追问芯片（含缺时间时 `[📍 按当前大屏时刻查询]`）。

---

## 8. 评测与验收体系

1. **离线规则回归零破坏**：`PLANNER=rule` 下既有 `tests/m6/`、`tests/server/`、`dashboard/tests/` 及 `06_eval_m6_agent.py --planner rule` 100% 原样通过。
2. **企业级记忆与多 Agent 调用合理性专项单测**：
   - `test_enterprise_memory.py`：测试 SQLite `002.sql` 迁移与备份、进程重启后跨会话 L4 长期记忆持久化召回、同主题偏好冲突 `superseded` 覆盖链、L3 超长会话情景压缩与跨会话召回、事实防火墙拦截瞬态风险分入库、事务失败连带回滚及 `DELETE /api/memories/{id}` 遗忘权。
   - `test_multi_graph.py`：测试单域问题仅唤醒 1 个专家（不陪跑）、单向因果 DAG 拦截逆向协查（如 `obs_env -> forecast_risk` 物理拒绝）、`FactLedger` 相同参数去重零重复查库、强制 `rationale` 审计落盘及账本防幻觉一次自愈。
3. **真实 DeepSeek 端到端评测落盘**：通过 `--probe` 探测后运行 `python scripts/06_eval_m6_agent.py --planner llm --suite release`，在 `202606-v2` 正式包上产出 `results/agent_trace.json`、`results/agent_eval.md`、`results/risk_report.md` 并更新实施验收记录。
