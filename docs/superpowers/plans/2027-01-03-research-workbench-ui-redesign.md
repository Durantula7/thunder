# Research Workbench, Live Thread Spine, Session History & Streaming Report Preview Implementation Plan

> **For agentic workers:** Follow TDD and keep strict file ownership across swarm workers.

**Goal:** Upgrade the M6 assistant from a narrow overlay drawer into a masthead-docked `1920 × 988` 3-column Research Workbench featuring (1) a live vertical `THREAD` node-and-rail thinking spine, (2) full persistent multi-session history CRUD with a collapsible left sidebar, and (3) a default-collapsed right-hand Dispatch Report Document Previewer that slides open and streams 5-section reports live.

**Spec:** `docs/superpowers/specs/2027-01-03-research-workbench-ui-redesign.md`

## Global Constraints

- **Zero Regression on Existing Suites:** Keep `GET/POST /api/chat` and `POST /api/reports` synchronous behavior intact for `PLANNER=rule` and CLI/eval harnesses; keep `#stage` `1920 × 1080` single-screen layout (`<main>` stays mounted under the workbench so map selection sync & `locate` jump work instantaneously without changing URL hash unless `applySelection` runs); only use `<article>` elements for chat turns in the middle pane.
- **SQLite Migration Rule:** Migration file MUST be named `src/thunder/storage/migrations/003.sql` (`int(file.stem) == 3`, ending with `INSERT INTO schema_migrations(version) VALUES (3); PRAGMA user_version=3;`). Keep `tests/server/test_storage.py` 100% green.
- **OpenAPI & `api.d.ts` Parity:** `dashboard/src/api.d.ts` single-line `export type Name = { ... };` declarations and `ApiOperations` (`39` operations, `36` paths; SSE operations `("replay", "chatStream", "createReportStream")`) MUST match `server/contracts/__init__.py` and `docs/contracts/openapi.json` (`tests/server/test_http.py::test_openapi`).
- **Layout Defaults:** Left `SessionSidebar` (`268px` ↔ `48px` collapsible); Right `ReportPreviewPane` MUST default to collapsed (`reportPaneOpen = false`) when no report is active, sliding open automatically (`~820px`) when a report starts streaming, completes, or is clicked from a turn's Report File Card / report list. Never dump raw `<pre>` report text inside the left dialogue bubbles.

---

### Piece 1 (`backend-stream`): SQLite `003.sql` Session Directory, Streaming Report Pipeline & OpenAPI Sync

**Owned Files:**
- Create: `src/thunder/storage/migrations/003.sql`
- Modify: `src/thunder/storage/sqlite.py`
- Modify: `src/thunder/application/reports.py`
- Modify: `src/thunder/application/turns.py`
- Modify: `src/thunder/agent/multi/tools_v2.py`
- Modify: `src/thunder/agent/multi/supervisor_graph.py`
- Modify: `server/contracts/__init__.py`
- Modify: `server/routes/sessions.py`
- Modify: `server/runtime.py`
- Modify: `dashboard/src/api.d.ts`
- Modify: `docs/contracts/openapi.json`
- Modify: `tests/server/test_http.py`, `tests/server/test_chat_stream.py`

**Deliverables & Verification:**
1. `003.sql` + `AgentStore`: session columns (`operator_id`, `title`, `preview_text`, `turn_count`, `report_count`, `latest_report_id`, `pinned`, `deleted_at`) + backfill + `list_sessions(operator_id, *, q="", offset=0, limit=50)`, `update_session(session_id, operator_id, *, title=None, pinned=None)`, `delete_session(session_id, operator_id)`, and `trace_steps` hydrated on `page(..., history=True)`.
2. `prepare_report(..., on_chunk=None)` emitting progressive section chunks (`# 雷电风险预警报告\n\n## 一、概况...`, `## 二、风险研判...`, `## 三、重点线路...`, `## 四、措施建议...`, `## 五、说明...`) as each query completes (and chunking cached reports smoothly on hit); `execute_report_stream(...)` SSE generator for `POST /api/reports/stream` (`report_meta`, `report_chunk`, `done`) with `AgentStore` lease + idempotency replay + disconnect rollback.
3. `POST /api/chat/stream` enriched with `thread_node` events (`plan_ready`, `dataset_using`, `tool_step`, `peer_fork`, `audit_verified`) and `report_open` / `report_chunk` forwarding when `compile_warning_report` executes.
4. Sync `server/contracts/__init__.py`, `dashboard/src/api.d.ts`, `docs/contracts/openapi.json`, and `tests/server/test_http.py::test_openapi` (`39` ops, `36` paths). Run `pytest tests/server tests/m6 -v`.

---

### Piece 2 (`workbench-ui`): 3-Column Research Workbench, `ThreadSpine`, Collapsible `SessionSidebar` & `ReportPreviewPane`

**Owned Files:**
- Create: `dashboard/src/SessionSidebar.vue`
- Create: `dashboard/src/ThreadSpine.vue`
- Create: `dashboard/src/ReportPreviewPane.vue`
- Modify: `dashboard/src/Assistant.vue`
- Modify: `dashboard/src/useAssistant.ts`
- Modify: `dashboard/src/ToolEvidence.vue`
- Modify: `dashboard/src/markdown.ts`
- Modify: `dashboard/src/App.vue`
- Modify: `dashboard/src/utility.css`
- Modify: `dashboard/tests/test_dashboard.py`

**Deliverables & Verification:**
1. Run `modern-web-guidance` searches first; implement masthead-docked `1920 × 988` 3-column workbench (`top: 92px`, no `.shade` backdrop) harmonized with `utility.css` (`#006D63` jade, `#EAF1F1` porcelain, `#FFFFFF` sheet, `#163C41` ink, `#D37E26` amber user card accent, `Rajdhani` numerals).
2. `SessionSidebar.vue`: collapsible (`268px` ↔ `48px`), `+ 新建研判对话`, search filter, Pinned/Today/Earlier session list with inline rename, pin, delete, `[📄]` report badge, and restoration of historical messages + `THREAD` steps + report references.
3. `ThreadSpine.vue`: vertical `2px` spine rail per `<article>` turn (`○ THREAD - N`) connecting User Card → Memory/Orchestrator Rationale Card → `Using ⊞ <sources>` Data Card → Specialist Execution & `🤝` Peer Fork Cards (with inline KPI highlights) → Verified Answer Card + `📄 预警报告文件卡` (opening the right pane on click; auto-collapsible intermediate nodes after turn completion).
4. `ReportPreviewPane.vue`: **default collapsed** (`reportPaneOpen = false`), auto-slides open (`~820px`) and renders live streaming Markdown chapters (`POST /api/reports/stream` in `llm`/online mode or chat `report_chunk`, keeping `POST /api/reports` fallback when `createReportStream` isn't advertised or in `rule` mode if needed), featuring Dispatch Dossier header, colored risk-level table badges, `[公文排版 | Markdown 源码]` toggle (`<pre>` in source mode), session report switcher, copy, `保存报告` `.md` download, print/PDF, and `收起预览` button.
5. Verify `npm --prefix dashboard run build` (`0` errors) and `pytest dashboard/tests/test_dashboard.py -v`.

---

### Piece 3 (`e2e-verifier`): Full-Stack E2E Integration, Visual Audit & Screenshots

**Owned / Audited Files:**
- Modify: `dashboard/tests/test_server_e2e.py` (update raw `.answer pre` checks to match the new right-side `ReportPreviewPane` while keeping all `rule` + `llm` E2E tests green, and add comprehensive E2E tests for collapsible left history sidebar, session switching/renaming/deleting, vertical `THREAD` thinking spine, and default-collapsed → slide-open streaming right-side report preview).
- Execute `npm --prefix dashboard run build` + full repository `pytest` suite + capture full-window `1920×1080` / `1366×768` Chromium screenshots of (1) spacious default 2-pane view (collapsible history + `THREAD` thinking spine) and (2) 3-pane split view with right-hand streaming/rendered Dispatch Report Previewer!
