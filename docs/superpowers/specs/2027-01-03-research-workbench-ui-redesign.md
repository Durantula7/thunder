# 智能研判三栏工作台、实时思考链路树、历史会话与右侧流式报告预览设计方案

- **日期**：2027-01-03
- **适用仓库**：`d:/thunder/thunder`
- **关联前置规格**：`docs/superpowers/specs/2027-01-02-m6-multi-agent-redesign.md`

---

## 1. 设计目标与交互形态（已确认方案 A）

将原有的右侧窄抽屉弹窗（`.shade > aside.chat`）升级为**顶栏（92px 松石绿主导航）下嵌的 `1920 × 988` 全幅三栏「智能研判工作台」**，延续国网配调控制台视觉基因（松石绿 `#006D63`、冷瓷底台 `#EAF1F1`、监测白纸 `#FFFFFF`、深松墨色 `#163C41`、琥珀提问脉冲 `#D37E26`、`Rajdhani` 等宽数字）：

1. **左栏：可折叠历史研判会话栏（`SessionSidebar.vue`）**
   - 展开态宽 `268px`，支持一键收起为 `48px` 极简图标轨（含展开、新建对话、记忆库快捷入口）；
   - 支持新建研判、搜索过滤、按“置顶 / 今天 / 更早”分组展示历史会话（自动提炼业务标题、消息轮数、`📄` 报告数角标）、内联重命名、置顶/取消置顶、删除会话；
   - 点击任意历史会话可完整恢复多轮问答、每轮的 `THREAD` 纵向思考链路节点及关联报告（切换到有报告的会话时可在对话卡一键打开右侧报告预览）。
2. **中左主栏：自然语言对话 + 纵向轨道式实时思考链路（`ThreadSpine.vue`）**
   - 顶部配备紧凑**态势锚点联动条**（显示大屏当前日期帧、产品预报头与选中线路，支持一键切回 3D/2D 态势地图定位高亮，以及 `🧠 记忆库` 切换）；
   - **默认宽敞阅读态**：进入工作台且未触发/点开报告时，**右侧报告预览舱默认收起（`0px`）**，主对话与思考链路区居中舒展；
   - **纵向 `THREAD` 思考轨道（参照参考图语法）**：每轮以 `○ THREAD - N` 起始，左侧 `2px` 垂直母线串联：
     - `👤 用户指令卡`（暖琥珀左边框 `#D37E26`）
     - `🧠 记忆召回与总控拆解卡`（展示命中的持久记忆、消解后的时空目标与必填 `rationale` 调度理由）
     - `⊞ 数据源挂载卡（Using ⊞ ...）`（青蓝色左边框 `#2a7396`，清晰列出调取的分区表/预测数组/台账文件）
     - `⚡ 专家执行与微结果节点`（展示专家徽章、耗时、内联关键指标摘要条；发生跨智能体单向 DAG 协查时渲染分叉轨 `🤝 运维处置 → 预测风险`）
     - `🤖✓ 零幻觉核验收束与结论节点`（渲染安全 Markdown 结论与 `[E*]/[M*]/[R*]` 可点击胶囊；**若产生报告，绝不在气泡内倾倒 `<pre>` 原文，仅渲染一张精致的「📄 预警报告文件卡」**）。
   - 执行期间链路全程实时展开生长；完成后支持一键收起/展开中间思考节点。
3. **右栏：默认收起、触发即滑出的独立公文级流式报告预览舱（`ReportPreviewPane.vue`）**
   - **触发滑出时机**：① 用户在对话中请求生成预警报告；② 用户点击“生成当前报告”或“按本次回答生成全域报告”；③ 用户点击对话流中的「📄 预警报告文件卡」或会话报告切换器；支持随时点击 `收起预览` 关回右侧舱恢复宽屏对话。
   - **流式生成与排版预览**：无论是按钮直出（`POST /api/reports/stream`）还是聊天触发（`POST /api/chat/stream` 内联 `report_open` / `report_chunk` 事件），右侧纸张画布均按五段结构（概况 → 风险研判 → 重点线路彩色等级表 → 分级防雷措施 → 边界说明与 `[E1]~[E5]` 溯源脚注）**实时逐章流式渲染上屏**；顶部工具栏提供本会话报告切换下拉框、`[公文排版 | Markdown 源码]` 视图切换、复制、`保存报告`（下载 `.md`）与打印导出。

---

## 2. 后端扩展架构与接口契约

### 2.1 SQLite `003.sql` 会话目录迁移
利用 `AgentStore` 自动迁移机制新增 `src/thunder/storage/migrations/003.sql`（`PRAGMA user_version=3`）：
- 为 `sessions` 表增量添加：`operator_id TEXT NOT NULL DEFAULT 'default'`、`title TEXT NOT NULL DEFAULT ''`、`preview_text TEXT NOT NULL DEFAULT ''`、`turn_count INTEGER NOT NULL DEFAULT 0`、`report_count INTEGER NOT NULL DEFAULT 0`、`latest_report_id TEXT`、`pinned INTEGER NOT NULL DEFAULT 0`、`deleted_at TEXT`，并基于已有 `messages`/`reports` 自动回填既有会话标题与计数；
- `AgentStore.commit()` 在首轮自动从用户问题提炼 `≤ 20` 字干净标题（如 `FDR-05 06-15 风险研判`），同步更新 `preview_text`、`turn_count`、`report_count`、`latest_report_id`；
- `GET /api/sessions/{session_id}/messages` 返回的每个 `Turn` 扩展可选字段 `trace_steps: list[TraceStep] | None = None`，使切换历史会话时一次请求即可完整复原每轮 `THREAD` 思考链路节点。

### 2.2 新增与增强 HTTP / SSE 接口（同步更新 `openapi.json` 与单行 `api.d.ts`）
1. `GET /api/sessions`（`operation_id: listSessions`）：按 `X-Operator-Id`（默认 `"default"`）分页查询未删除且非空（`turn_count > 0 OR report_count > 0`）的历史会话（`pinned DESC, updated_at DESC`），支持可选 `q` 关键词过滤，返回 `SessionPage`。
2. `PATCH /api/sessions/{session_id}`（`operation_id: updateSession`）：支持修改 `title` 与 `pinned`，返回 `SessionSummary`。
3. `DELETE /api/sessions/{session_id}`（`operation_id: deleteSession`）：软删除指定历史会话（写入 `deleted_at`），返回 `DeletedSession`。
4. `POST /api/reports/stream`（`operation_id: createReportStream`，`text/event-stream`）：按五段取证进度逐段推送 `report_meta`、`report_chunk`（每完成 `E1`、`E2+E3`、`E4`、`E5` 即推送对应章节 Markdown 增量）、`done`（同事务提交并返回完整 `CreatedReport`，复用同一 `report_key` 幂等快照）；保留原同步 `POST /api/reports` 兼容 `rule` 模式与既有测试。
5. `POST /api/chat/stream` 事件增强：新增结构化 `thread_node`（细分记忆命中、总控规划、`Using ⊞` 数据源挂载、专家工具微摘要、单向协查分叉、核验完成）及聊天内触发报告时的 `report_chunk` 实时转发。
