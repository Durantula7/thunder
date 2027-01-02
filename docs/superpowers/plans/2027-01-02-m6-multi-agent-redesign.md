# M6 Multi-Agent & Enterprise Persistent Memory Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a genuine LangGraph Multi-Agent system (`PLANNER=llm`) backed by an enterprise-grade 4-tier SQLite-persisted memory system, strict causal-DAG inter-agent call rationality with shared reference data tools (leaving a clean `KnowledgePort` seam while skipping RAG for now), deterministic FactLedger anti-hallucination verification, and an upgraded SSE streaming + Memory Drawer Vue frontend, with zero regression on offline `PLANNER=rule` suites.

**Architecture:** `LightningAgent` keeps `planner="rule"` on the preserved v1 deterministic engine and routes `planner="llm"` to `src/thunder/agent/multi/`. SQLite migration `002.sql` adds `memory_episodes` (L3 rolling & cross-session episodic recall) and `memory_long_term` (L4 cross-session watchlist/preferences/notes with upsert-supersede governance and fact-memory firewall) committed atomically inside `AgentStore`. An `OrchestratorAgent` dispatches 1–3 autonomous ReAct specialists (`ObservationAgent`, `RiskAssessmentAgent`, `ActionAndReportAgent`) over shared read-only reference tools, governed by adaptive single-vs-parallel wakeup, strict unidirectional causal DAG (`Action → Risk/Obs`, `Risk → Obs`, `Obs → ∅`, `depth <= 1`), `FactLedger` signature deduplication, and mandatory `rationale` logging.

**Tech Stack:** Python 3.11, `langgraph>=1.0`, `langchain-core>=1.0`, `langchain-openai>=1.0`, `pydantic>=2`, `fastapi`, `sqlite3` (WAL), Vue 3.5 + TypeScript + Vite, `pytest`, `playwright`.

**Spec:** `docs/superpowers/specs/2027-01-02-m6-multi-agent-redesign.md`

## Global Constraints

- **De-scoped RAG Boundary:** Do NOT implement BM25, vector embeddings, or custom synonym retrieval engines in this plan; define a lightweight `KnowledgePort` protocol wrapping existing deterministic `Queries.call("findMeasures")` + `Queries.call("getRegulation")` (excluding `M006` on 10 kV) so a future RAG module can plug in cleanly.
- **Enterprise Memory Invariants:** SQLite migration file MUST be named `src/thunder/storage/migrations/002.sql` (`int(file.stem) == 2`) ending with `INSERT INTO schema_migrations(version) VALUES (2); PRAGMA user_version=2;`. Existing v1 `AgentStore` version-switch behavior in `tests/server/test_storage.py::test_stale_workers_and_version` must remain intact when `schema_version` is absent. Never store transient numeric risk scores or stroke counts in `memory_long_term`; scrub keys/passwords/local paths before any memory write.
- **Multi-Agent Call Rationality (Causal DAG):** `ALLOWED_PEER_EDGES = {"action_report": frozenset({"forecast_risk", "obs_env"}), "forecast_risk": frozenset({"obs_env"}), "obs_env": frozenset()}`. `consultation_depth <= 1`, max `2` peer consultations and max `8` total tool calls per turn, every dispatch/consultation requires a non-empty `rationale: str`, and `FactLedger` deduplicates identical `(tool_name, canonical_args)` calls within a turn.
- **Domain & Anti-Goal Red Lines:** Grid `65 × 71 = 4,615` (`2 km`), lines `FDR-01`..`FDR-10`, window `[2026-06-01T00:00:00, 2026-07-01T00:00:00)`, unrounded raw score determines color (`0.49996` is `orange`), never read host OS clock (`datetime.now()`), never silently fall back from `llm` to `rule`, never stream unverified draft numbers before `DeterministicAuditGuard` passes.
- **Contract & Git Discipline:** Keep single-line `export type Name = { ... };` format in `dashboard/src/api.d.ts` in sync with `docs/contracts/openapi.json` and `tests/server/test_http.py::test_openapi`. Stage only task-owned files (`git add <paths>`), never `git add -A`.

## Review Focus

1. **Contradictory long-term preferences & transient fact pollution:** Updating an existing preference topic (e.g. changing watchlist from `FDR-05` to `FDR-01`) must atomically mark the old row `status='superseded'` with `superseded_by` (never leaving two active conflicting rows), and attempts to persist transient risk scores (`"FDR-05 风险分 0.6772"`) into `memory_long_term` must be rejected by the Fact-Memory Firewall (pinned in Task 1).
2. **100% missing weather window (~57.6% NaN dataset):** Corridor weather aggregation over hours/cells where an element is entirely `None` must return `None` (`null`) with `missing_ratio=1.0`, never `0.0` or `NaN` (pinned in Task 2).
3. **Display-rounded threshold boundary (`raw_risk_score = 0.49996`):** Prose/tables displaying `0.5000` alongside `橙色` (`orange`) must pass `DeterministicAuditGuard`, whereas pairing it with `红色` (`red`) must fail and trigger repair (pinned in Task 3).
4. **Reverse/cyclic peer call (`obs_env -> forecast_risk`), duplicate tool query & fenced JSON:** `OrchestratorAgent` must parse ```` ```json ```` fenced output; reverse peer calls against `ALLOWED_PEER_EDGES` or `depth >= 1` calls must be hard-rejected; identical tool queries across specialists must return cached `FactLedger` evidence without hitting `Queries.call` twice (pinned in Task 4).
5. **Mid-stream SSE disconnect, atomic memory rollback & idempotent SSE retry:** Disconnecting mid-stream or failing final request commit must roll back traces, messages, `memory_episodes`, and `memory_long_term` together; retrying `/api/chat/stream` with a completed `Idempotency-Key` must replay `done` without re-calling the LLM (pinned in Task 1 & Task 5).

---

## File Map

- **Create (Enterprise Memory & Multi-Agent Core):**
  - `src/thunder/storage/migrations/002.sql` — Adds `memory_episodes` and `memory_long_term` tables + partial unique index on active topics + `PRAGMA user_version=2`.
  - `src/thunder/agent/multi/__init__.py` — Exports `MultiAgentEngine`.
  - `src/thunder/agent/multi/state.py` — Models for `AnchorState`, `EntityBlackboard`, `TurnDigest`, `DialogueDigest`, `SessionMemoryV2`, `LongTermMemoryOp`, `RecalledMemoryBundle`, `FactEntry`, `FactLedger` (with canonical signature dedup cache), `SpecialistTask` (requiring `rationale`), `OrchestrationPlan`, `SuggestionChip`.
  - `src/thunder/agent/multi/memory.py` — L1/L2 v1→v2 upgrade & blackboard extraction, relative time algebra, L3 episodic compaction & cross-session recall, L4 Fact-Memory Firewall + upsert/supersede logic, secret/path scrubber.
  - `src/thunder/agent/multi/tools_v2.py` — `KnowledgePort` protocol (`DefaultTableKnowledgePort` wrapping `findMeasures` + `getRegulation`, no RAG) + 12 tools (1 capability + 3 shared reference tools [`lookup_line_profile`, `query_line_fault_history`, `lookup_measures_and_regulations`] + 2 observation/weather tools + 5 forecast/risk tools + 1 five-section report tool) with `FactLedger` deduplication & auto-registration.
  - `src/thunder/agent/multi/verifier.py` — `audit_answer()` millisecond fact/level/ID/red-line checker + `render_ledger_fallback()`.
  - `src/thunder/agent/multi/orchestrator.py` — `OrchestratorAgent` (consumes 4-tier `RecalledMemoryBundle`, resolves coreferences/relative times, enforces adaptive minimal specialist dispatch with mandatory `rationale` and tiered guardrails).
  - `src/thunder/agent/multi/specialists.py` — ReAct subgraphs for `ObservationAgent` (`obs_env`), `RiskAssessmentAgent` (`forecast_risk`), `ActionAndReportAgent` (`action_report`) + `ALLOWED_PEER_EDGES` DAG-enforced `consult_peer_specialist`.
  - `src/thunder/agent/multi/synthesizer.py` — `SynthesizerAgent` (natural Markdown answer + inline `[E*]/[M*]/[R*]` citations + L4 `memory_ops` extraction + `SuggestionChip` generation + 1-shot audit repair).
  - `src/thunder/agent/multi/supervisor_graph.py` — Master `StateGraph` (`MultiAgentEngine`) coordinating 4-tier memory load → orchestrator → parallel waves / DAG peer consultation → synthesizer → audit guard → memory ops packaging + SSE event callbacks.
- **Modify (Storage, Server & OpenAPI Contracts):**
  - `src/thunder/storage/sqlite.py` — Extend `AgentStore` with `recall_memories()`, `list_memories()`, `delete_memory()`, and atomic L3/L4 writes inside `commit()` while keeping v1 `reserve()` version-switch compatibility.
  - `src/thunder/agent/graph.py` & `src/thunder/agent/planners.py` — Route `planner="llm"` to `MultiAgentEngine` (preserving `rule` and `LLMPlanner(mock)` v1 tests); update `preflight()`.
  - `server/contracts/__init__.py`, `src/thunder/application/turns.py`, `server/routes/sessions.py`, `server/runtime.py`, `docs/contracts/openapi.json`, `dashboard/src/api.d.ts` — Add `POST /api/chat/stream`, `GET /api/memories`, `DELETE /api/memories/{memory_id}`, and extended `Chat`/`TraceStep` schemas.
- **Create / Modify (Frontend Dashboard):**
  - `dashboard/src/markdown.ts` (Create) — XSS-safe Markdown + clickable `[E*]/[M*]/[R*]` citation pills.
  - `dashboard/src/useAssistant.ts`, `dashboard/src/Assistant.vue`, `dashboard/src/ToolEvidence.vue` (Modify) — `🧠 记忆库` persistent memory drawer (list & delete L4 memories + view L3 episodes), live Multi-Agent collaboration & `rationale` bar, Markdown + citation linkage, smart `SuggestionChip` buttons.
- **Create / Modify (Tests & Evaluation):**
  - `tests/m6/test_enterprise_memory.py`, `tests/m6/test_multi_tools.py`, `tests/m6/test_multi_verifier.py`, `tests/m6/test_multi_graph.py`, `tests/server/test_chat_stream.py` (Create).
  - `tests/server/test_http.py`, `dashboard/tests/test_dashboard.py`, `dashboard/tests/test_server_e2e.py`, `scripts/06_eval_m6_agent.py`, `docs/M6与C侧1.1.0实施与验收记录.md` (Modify).

---

### Task 1: Enterprise 4-Tier Persistent Memory (`002.sql`, `AgentStore`, `state.py` & `memory.py`)

**Files:**
- Create: `src/thunder/storage/migrations/002.sql`
- Modify: `src/thunder/storage/sqlite.py`
- Create: `src/thunder/agent/multi/__init__.py`
- Create: `src/thunder/agent/multi/state.py`
- Create: `src/thunder/agent/multi/memory.py`
- Test: `tests/m6/test_enterprise_memory.py`

**Interfaces:**
- Consumes: `AgentStore` (`src/thunder/storage/sqlite.py`), `thunder.config.{TIME_ORIGIN, TIME_MAX_EXCLUSIVE}`, `thunder.grid_utils.{parse_event_time, forecast_window}`
- Produces:
  - SQLite tables `memory_episodes` and `memory_long_term` (`PRAGMA user_version=2`)
  - `AgentStore` methods:
    - `recall_memories(principal_id: str = "default", *, line_ids: list[str] | None = None, query_text: str = "", limit_ltm: int = 6, limit_episodes: int = 3) -> dict`
    - `list_memories(principal_id: str = "default", *, limit: int = 50) -> dict`
    - `delete_memory(memory_id: str, principal_id: str = "default") -> dict`
    - `commit(..., episodes: list[dict] | None = None, memory_ops: list[dict] | None = None)` (atomic within existing commit transaction)
  - `memory.py`: `load_session_memory`, `scrub_user_message`, `resolve_relative_time`, `validate_memory_ops` (Fact-Memory Firewall), `prepare_turn_memory_updates`

- [ ] **Step 1: Write failing tests in `tests/m6/test_enterprise_memory.py` (including Review Focus #1 & #5 rollback)**

```python
import sqlite3
import time
from contextlib import closing
import pytest
from thunder.storage.sqlite import AgentStore
from thunder.agent.multi.memory import (
    load_session_memory,
    resolve_relative_time,
    scrub_user_message,
    validate_memory_ops,
)
from thunder.agent.multi.state import LongTermMemoryOp


def test_migration_002_persists_across_restarts_and_supersedes_conflicting_topics(tmp_path):
    # Review Focus #1: Supersede chain + cross-session persistence across new AgentStore instances
    db_path = tmp_path / "enterprise.sqlite3"
    store = AgentStore(db_path)

    lease1 = store.reserve("chat", "202606-v2", "req-1", session_id="sess-1", payload={"message": "m1"}, key="k1")
    store.commit(
        lease1,
        trace_id="tr-1",
        result={"chat": {"status": "answered", "planner": "llm", "request_id": "req-1"}, "state": {"schema_version": 2, "context_version": "202606-v2"}, "calls": [], "evidence": [], "steps": []},
        deadline=time.monotonic() + 5,
        elapsed_ms=10,
        message="我主要负责 FDR-05 和 FDR-07",
        memory_ops=[
            {"kind": "watchlist", "topic_key": "watchlist:primary_lines", "content": "重点关注线路 FDR-05、FDR-07", "line_ids": ["FDR-05", "FDR-07"], "importance": 5}
        ],
        episodes=[
            {"turn_start": 1, "turn_end": 1, "time_anchor": "2026-06-15T12:45:00", "line_ids": ["FDR-05"], "summary_text": "排查了 6月15日12:45 FDR-05 红色风险"}
        ],
    )

    # Simulate process restart + new session_id="sess-2" updating the same topic_key
    restarted = AgentStore(db_path)
    recalled = restarted.recall_memories("default", line_ids=["FDR-05"])
    assert len(recalled["long_term"]) == 1 and "FDR-07" in recalled["long_term"][0]["content"]
    assert len(recalled["episodes"]) == 1 and "红色风险" in recalled["episodes"][0]["summary_text"]

    lease2 = restarted.reserve("chat", "202606-v2", "req-2", session_id="sess-2", payload={"message": "m2"}, key="k2")
    restarted.commit(
        lease2,
        trace_id="tr-2",
        result={"chat": {"status": "answered", "planner": "llm", "request_id": "req-2"}, "state": {"schema_version": 2, "context_version": "202606-v2"}, "calls": [], "evidence": [], "steps": []},
        deadline=time.monotonic() + 5,
        elapsed_ms=10,
        message="以后改盯 FDR-01",
        memory_ops=[
            {"kind": "watchlist", "topic_key": "watchlist:primary_lines", "content": "重点关注线路改为 FDR-01", "line_ids": ["FDR-01"], "importance": 5}
        ],
    )
    active = restarted.list_memories("default")["items"]
    assert len(active) == 1 and "FDR-01" in active[0]["content"]
    deleted = restarted.delete_memory(active[0]["memory_id"], "default")
    assert deleted["deleted"] is True and restarted.list_memories("default")["items"] == []


def test_fact_memory_firewall_blocks_transient_risk_scores_and_secrets():
    # Review Focus #1: transient computed risk scores or API keys must never enter L4 long-term memory
    raw_ops = [
        LongTermMemoryOp(kind="domain_note", topic_key="score:fdr05", content="FDR-05 风险分 0.6772，落雷 3101 次"),
        LongTermMemoryOp(kind="preference", topic_key="pref:style", content="回答优先使用对比表格，key=sk-secret999"),
    ]
    safe = validate_memory_ops(raw_ops)
    assert len(safe) == 1
    assert safe[0]["topic_key"] == "pref:style" and "sk-secret" not in safe[0]["content"]


def test_failed_commit_rolls_back_long_term_and_episodic_memories_atomically(tmp_path):
    store = AgentStore(tmp_path / "rollback.sqlite3")
    lease = store.reserve("chat", "v2", "req-rb", session_id="s-rb", payload={"message": "q"}, key="k-rb")
    with closing(sqlite3.connect(store.path)) as db:
        db.execute("CREATE TRIGGER fail_req BEFORE UPDATE ON requests WHEN NEW.state='done' BEGIN SELECT RAISE(FAIL,'boom'); END")
        with pytest.raises(sqlite3.IntegrityError):
            store.commit(
                lease,
                trace_id="tr-rb",
                result={"chat": {"status": "answered", "planner": "llm", "request_id": "req-rb"}, "state": {}, "calls": [], "evidence": [], "steps": []},
                deadline=time.monotonic() + 5,
                elapsed_ms=5,
                message="q",
                memory_ops=[{"kind": "preference", "topic_key": "t1", "content": "简洁汇报", "line_ids": [], "importance": 3}],
                episodes=[{"turn_start": 1, "turn_end": 1, "time_anchor": None, "line_ids": [], "summary_text": "ep1"}],
            )
        assert db.execute("SELECT count(*) FROM memory_long_term").fetchone()[0] == 0
        assert db.execute("SELECT count(*) FROM memory_episodes").fetchone()[0] == 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -m pytest tests/m6/test_enterprise_memory.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'thunder.agent.multi'`)

- [ ] **Step 3: Implement `002.sql`, extend `AgentStore` in `sqlite.py`, and implement `multi/state.py` & `multi/memory.py`**

Create `src/thunder/storage/migrations/002.sql` (`PRAGMA user_version=2`). Extend `AgentStore` keeping v1 `reserve()` behavior unchanged when `schema_version` is absent (so `tests/server/test_storage.py` passes untouched) while preserving v2 `anchors` & `dialogue_digest` and clearing `blackboard` on version changes. Implement `FactLedger` (including canonical `(tool_name, canonical_args)` dedup lookup `ledger.find_cached(tool_name, args)`), `SessionMemoryV2`, relative time algebra, Fact-Memory Firewall (rejecting strings matching transient computed score/count patterns like `(?:风险分|概率均值|落雷)\s*[:为]?\s*\d` from entering `memory_long_term`), and 6-turn episodic compaction.

- [ ] **Step 4: Run new memory tests and existing storage tests**

Run: `.\.venv\Scripts\python.exe -m pytest tests/m6/test_enterprise_memory.py tests/server/test_storage.py -v`
Expected: PASS (all tests green)

- [ ] **Step 5: Commit Task 1**

```powershell
git add src/thunder/storage/migrations/002.sql src/thunder/storage/sqlite.py src/thunder/agent/multi/__init__.py src/thunder/agent/multi/state.py src/thunder/agent/multi/memory.py tests/m6/test_enterprise_memory.py
git commit -m "feat(m6): add 4-tier SQLite persistent enterprise memory and FactLedger state"
```

---

### Task 2: Shared Reference Data Tools, Pluggable `KnowledgePort` (No RAG) & Domain Specialist Tools (`tools_v2.py`)

**Files:**
- Create: `src/thunder/agent/multi/tools_v2.py`
- Test: `tests/m6/test_multi_tools.py`

**Interfaces:**
- Consumes: `Queries`, `FactLedger`, `thunder.application.reports.prepare_report`, `thunder.application.evidence.{checked, check_forecast, check_observations, check_ranking, regulation_refs, sources}`
- Produces:
  - `KnowledgePort(Protocol)` & `DefaultTableKnowledgePort` (wraps `Queries.call("findMeasures")` + `Queries.call("getRegulation")` with 10 kV `M006` exclusion; zero BM25/vector RAG)
  - `SPECIALIST_TOOLS: dict[str, tuple[str, ...]]` mapping:
    - `"obs_env"`: `("query_lightning_activity", "query_corridor_weather", "lookup_line_profile", "query_line_fault_history")`
    - `"forecast_risk"`: `("query_grid_forecast", "assess_lines_risk", "rank_all_lines", "query_risk_trajectory", "diagnose_forecast_verification", "lookup_line_profile", "query_line_fault_history", "lookup_measures_and_regulations")`
    - `"action_report"`: `("lookup_measures_and_regulations", "lookup_line_profile", "query_line_fault_history", "compile_warning_report")`
  - `ALL_V2_TOOLS: dict[str, ToolSpecV2]` (12 tools total including `inspect_system_capabilities`)
  - `execute_v2_tool(q: Queries, ledger: FactLedger, *, agent_name: str, iteration: int, tool_name: str, args: dict, trace_id: str, call_id: str, knowledge_port: KnowledgePort | None = None) -> dict` (automatically reuses cached `FactEntry` from `ledger` when `(tool_name, normalized_args)` was already queried in the same turn!)

- [ ] **Step 1: Write failing tests in `tests/m6/test_multi_tools.py` (including Review Focus #2 & FactLedger dedup)**

```python
import json
from thunder.agent.multi.state import FactLedger
from thunder.agent.multi.tools_v2 import ALL_V2_TOOLS, SPECIALIST_TOOLS, execute_v2_tool


def test_all_12_tools_execute_share_reference_tools_and_deduplicate_via_ledger(q, monkeypatch):
    assert len(ALL_V2_TOOLS) == 12
    assert "lookup_line_profile" in SPECIALIST_TOOLS["obs_env"]
    assert "lookup_measures_and_regulations" in SPECIALIST_TOOLS["forecast_risk"]
    assert "lookup_measures_and_regulations" in SPECIALIST_TOOLS["action_report"]

    ledger = FactLedger(version=q.version)
    calls = [
        ("supervisor", "inspect_system_capabilities", {}),
        ("obs_env", "lookup_line_profile", {"line_ids": ["FDR-05", "FDR-07"]}),
        ("obs_env", "query_lightning_activity", {"start_time": "2026-06-15T11:45:00", "end_time": "2026-06-15T12:45:00", "line_id": "FDR-05", "polarity": "negative"}),
        ("obs_env", "query_corridor_weather", {"start_time": "2026-06-15T10:00:00", "end_time": "2026-06-15T13:00:00", "line_id": "FDR-05"}),
        ("obs_env", "query_line_fault_history", {"line_ids": ["FDR-05"]}),
        ("forecast_risk", "query_grid_forecast", {"time": "2026-06-15T12:45:00", "line_id": "FDR-05"}),
        ("forecast_risk", "assess_lines_risk", {"line_ids": ["FDR-05", "FDR-07"], "time": "2026-06-15T12:45:00"}),
        ("forecast_risk", "rank_all_lines", {"time": "2026-06-15T12:45:00", "top_n": 5}),
        ("forecast_risk", "query_risk_trajectory", {"line_id": "FDR-05", "start_time": "2026-06-15T12:00:00", "end_time": "2026-06-15T15:00:00", "mode": "frames"}),
        ("forecast_risk", "diagnose_forecast_verification", {"time": "2026-06-15T12:45:00"}),
        ("action_report", "lookup_measures_and_regulations", {"risk_level": "red", "line_id": "FDR-05"}),
        ("action_report", "compile_warning_report", {"time": "2026-06-15T12:45:00", "top_n": 5}),
    ]
    for idx, (role, name, args) in enumerate(calls, 1):
        out = execute_v2_tool(q, ledger, agent_name=role, iteration=1, tool_name=name, args=args, trace_id="t1", call_id=f"c{idx}")
        assert out["result"]["ok"], f"{name} failed: {out}"
        assert json.loads(json.dumps(out["result"], allow_nan=False)) == out["result"]

    # Verify duplicate tool call hits FactLedger cache without calling q.call again
    hits = 0
    orig = q.call

    def counted(op, **kw):
        nonlocal hits
        hits += 1
        return orig(op, **kw)

    monkeypatch.setattr(q, "call", counted)
    dup = execute_v2_tool(q, ledger, agent_name="action_report", iteration=2, tool_name="query_line_fault_history", args={"line_ids": ["FDR-05"]}, trace_id="t1", call_id="c-dup")
    assert dup["result"]["ok"] and dup["deduplicated"] is True and hits == 0


def test_all_missing_weather_never_zero_fills_or_emits_nan(q, monkeypatch):
    # Review Focus #2
    orig = q.call

    def all_null_weather(op, **kw):
        if op == "getWeather":
            return {
                "version": q.version,
                "request_id": "r1",
                "total": 1,
                "next_offset": None,
                "items": [{"time": "2026-06-15T12:00:00", "cell_id": kw["cell_id"], "precip": None, "temp": None, "rh": None, "press": None, "ws": None, "missing_fields": ["precip", "temp", "rh", "press", "ws"]}],
            }
        return orig(op, **kw)

    monkeypatch.setattr(q, "call", all_null_weather)
    ledger = FactLedger(version=q.version)
    out = execute_v2_tool(q, ledger, agent_name="obs_env", iteration=1, tool_name="query_corridor_weather", args={"start_time": "2026-06-15T11:00:00", "end_time": "2026-06-15T13:00:00", "line_id": "FDR-05"}, trace_id="t2", call_id="cw")
    precip = out["result"]["data"]["elements"]["precip"]
    assert precip["mean"] is None and precip["max"] is None and precip["missing_ratio"] == 1.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -m pytest tests/m6/test_multi_tools.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `src/thunder/agent/multi/tools_v2.py`**

Implement `KnowledgePort` + `DefaultTableKnowledgePort` (deterministic table lookup via `findMeasures` + `getRegulation`), shared reference tools (`lookup_line_profile`, `query_line_fault_history`, `lookup_measures_and_regulations`), domain tools (`query_lightning_activity`, `query_corridor_weather`, `query_grid_forecast`, `assess_lines_risk`, `rank_all_lines`, `query_risk_trajectory`, `diagnose_forecast_verification`, `compile_warning_report`), and `FactLedger` signature deduplication (`deduplicated: True` reuses existing `evidence_id` without hitting storage). Keep `src/thunder/agent/tools.py` and `scripts/agent_tools.py` untouched.

- [ ] **Step 4: Run new and legacy tool tests**

Run: `.\.venv\Scripts\python.exe -m pytest tests/m6/test_multi_tools.py tests/m6/test_tools.py -v`
Expected: PASS

- [ ] **Step 5: Commit Task 2**

```powershell
git add src/thunder/agent/multi/tools_v2.py tests/m6/test_multi_tools.py
git commit -m "feat(m6): add shared reference tools, KnowledgePort seam, and deduplicated v2 specialist tools"
```

---

### Task 3: Deterministic FactLedger Audit Verifier & Fallback Renderer (`verifier.py`)

**Files:**
- Create: `src/thunder/agent/multi/verifier.py`
- Test: `tests/m6/test_multi_verifier.py`

**Interfaces:**
- Consumes: `FactLedger`, `OrchestrationPlan`
- Produces:
  - `AuditResult(ok: bool, violations: list[str], repair_prompt: str)`
  - `audit_answer(markdown: str, ledger: FactLedger, plan: OrchestrationPlan) -> AuditResult`
  - `render_ledger_fallback(ledger: FactLedger, plan: OrchestrationPlan) -> str`

- [ ] **Step 1: Write failing tests in `tests/m6/test_multi_verifier.py` (including Review Focus #3)**

Test `0.49996` (rounded display `0.5000`, true level `orange`/`橙`) passes when labeled `橙色` and fails when labeled `红色`; test fabricated `[E9]`, `M006`, `R999`, `"跳闸概率为 50%"`, `"可以开展带电作业"`, and missing mixed-query refusal detection; test `render_ledger_fallback()`.

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -m pytest tests/m6/test_multi_verifier.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `src/thunder/agent/multi/verifier.py`**

Implement millisecond regex + `FactLedger` structural audit checking citation IDs, per-line risk color binding against unrounded classification, `M006` ban, red-line unsafe assertions, and mixed-query refusal presence, plus deterministic fallback rendering.

- [ ] **Step 4: Run test to verify it passes**

Run: `.\.venv\Scripts\python.exe -m pytest tests/m6/test_multi_verifier.py -v`
Expected: PASS

- [ ] **Step 5: Commit Task 3**

```powershell
git add src/thunder/agent/multi/verifier.py tests/m6/test_multi_verifier.py
git commit -m "feat(m6): add deterministic FactLedger audit guard and fallback renderer"
```

---

### Task 4: Orchestrator, Causal-DAG Specialist Subgraphs & Supervisor Graph

**Files:**
- Create: `src/thunder/agent/multi/orchestrator.py`
- Create: `src/thunder/agent/multi/specialists.py`
- Create: `src/thunder/agent/multi/synthesizer.py`
- Create: `src/thunder/agent/multi/supervisor_graph.py`
- Modify: `src/thunder/agent/graph.py`
- Modify: `src/thunder/agent/planners.py`
- Test: `tests/m6/test_multi_graph.py`

**Interfaces:**
- Consumes: Tasks 1–3 (`SessionMemoryV2`, `FactLedger`, `ALL_V2_TOOLS`, `SPECIALIST_TOOLS`, `execute_v2_tool`, `audit_answer`, `render_ledger_fallback`)
- Produces:
  - `ALLOWED_PEER_EDGES = {"action_report": frozenset({"forecast_risk", "obs_env"}), "forecast_risk": frozenset({"obs_env"}), "obs_env": frozenset()}`
  - `MultiAgentEngine(model=None)` with `async def chat(self, q, message, context, state, trace_id, deadline, *, recalled_memories=None, board_hint=None, emit=None, max_iterations=6) -> dict` (returning `chat`, `steps`, `evidence`, `calls`, `draft`, `state`, `episodes`, `memory_ops`, `model_calls`)
  - Dual-track `LightningAgent` in `src/thunder/agent/graph.py` (`planner="llm"` → `MultiAgentEngine()`, while `planner="rule"`, `RulePlanner`, and direct `LLMPlanner(mock)` stay on v1 graph so all existing tests pass unmodified).

- [ ] **Step 1: Write failing tests in `tests/m6/test_multi_graph.py` (including Review Focus #4: causal DAG, single-agent minimal dispatch, fenced JSON, and 1-shot audit repair)**

```python
import asyncio
import json
import time
from uuid import uuid4
from langchain_core.messages import AIMessage
from thunder.agent.multi.supervisor_graph import MultiAgentEngine
from thunder.agent.multi.specialists import ALLOWED_PEER_EDGES


class ScriptedMultiLLM:
    def __init__(self, handler):
        self.handler = handler
        self.bound_tool_names = []

    def bind_tools(self, tools):
        clone = ScriptedMultiLLM(self.handler)
        clone.bound_tool_names = [t["function"]["name"] if isinstance(t, dict) else t.name for t in tools]
        return clone

    async def ainvoke(self, messages):
        return self.handler(messages, self.bound_tool_names)


def test_minimal_single_specialist_dispatch_and_causal_dag_peer_consultation(q):
    # Review Focus #4: fenced JSON + valid DAG edge (action_report -> forecast_risk) + depth=1 strips consult_peer_specialist
    assert ALLOWED_PEER_EDGES["obs_env"] == frozenset()
    invoked_roles = []
    depth1_tools = []

    def handler(messages, tools):
        sys_text = messages[0].content
        if "[ROLE:ORCHESTRATOR]" in sys_text:
            return AIMessage(
                content="""```json
                {
                  "route": "dispatch",
                  "intent_label": "targeted_mitigation",
                  "time_anchor": "2026-06-15T12:45:00",
                  "product": "near",
                  "head": 1,
                  "line_ids": ["FDR-05"],
                  "tasks": [
                    {
                      "specialist": "action_report",
                      "rationale": "用户询问FDR-05当前应对措施，由处置专家结合风险定级给出措施",
                      "goal": "确认FDR-05当前风险等级并匹配10kV防雷措施"
                    }
                  ]
                }
                ```"""
            )
        if "[ROLE:SPECIALIST:action_report]" in sys_text:
            invoked_roles.append("action_report")
            tool_count = sum(1 for m in messages if m.type == "tool")
            if tool_count == 0:
                assert "consult_peer_specialist" in tools
                return AIMessage(
                    content="",
                    tool_calls=[{
                        "id": "peer-1",
                        "name": "consult_peer_specialist",
                        "args": {
                            "target_specialist": "forecast_risk",
                            "rationale": "共享账本尚无FDR-05在12:45的风险等级，需先定级再选措施",
                            "question": "评估FDR-05在2026-06-15T12:45:00的风险等级",
                            "line_ids": ["FDR-05"],
                            "time": "2026-06-15T12:45:00",
                        },
                    }],
                )
            if tool_count == 1:
                return AIMessage(
                    content="",
                    tool_calls=[{
                        "id": "m-1",
                        "name": "lookup_measures_and_regulations",
                        "args": {"line_id": "FDR-05", "risk_level": "orange", "top_k": 3},
                    }],
                )
            return AIMessage(content="已完成定级协查与措施匹配。")
        if "[ROLE:SPECIALIST:forecast_risk]" in sys_text:
            invoked_roles.append("forecast_risk")
            depth1_tools.append(list(tools))
            if not any(m.type == "tool" for m in messages):
                return AIMessage(
                    content="",
                    tool_calls=[{
                        "id": "r-1",
                        "name": "assess_lines_risk",
                        "args": {"line_ids": ["FDR-05"], "time": "2026-06-15T12:45:00"},
                    }],
                )
            return AIMessage(content="已返回FDR-05风险定级。")
        if "[ROLE:SYNTHESIZER]" in sys_text:
            return AIMessage(content=json.dumps({
                "answer": "经协查评估，**FDR-05** 风险评估见 [E1]，配套 10 kV 防雷措施见 [E2]。",
                "memory_ops": [{"kind": "watchlist", "topic_key": "watchlist:primary", "content": "关注 FDR-05", "line_ids": ["FDR-05"], "importance": 4}],
                "suggestions": [{"label": "查看历史故障", "message": "FDR-05历史上出过哪些雷击故障？", "attach_context": False}],
            }, ensure_ascii=False))
        raise AssertionError(sys_text)

    engine = MultiAgentEngine(model=ScriptedMultiLLM(handler))
    out = asyncio.run(engine.chat(q, "记住我关注FDR-05，看看它6月15日12:45该采取什么防雷措施", None, {}, uuid4().hex, time.monotonic() + 15))
    assert out["chat"]["status"] == "answered"
    assert "obs_env" not in invoked_roles  # No unnecessary wakeup of ObservationAgent!
    assert depth1_tools and "consult_peer_specialist" not in depth1_tools[0]
    assert any(s["agent"] == "action_report->forecast_risk" for s in out["steps"])
    assert len(out["memory_ops"]) == 1 and out["chat"]["suggestions"]


def test_reverse_dag_peer_call_is_physically_blocked(q):
    # ObservationAgent has empty ALLOWED_PEER_EDGES (out-degree = 0) and never receives consult_peer_specialist
    seen_obs_tools = []

    def handler(messages, tools):
        sys_text = messages[0].content
        if "[ROLE:ORCHESTRATOR]" in sys_text:
            return AIMessage(content=json.dumps({
                "route": "dispatch",
                "intent_label": "obs_only",
                "tasks": [{"specialist": "obs_env", "rationale": "查询落雷实况", "goal": "查11:45至12:45实况"}],
            }))
        if "[ROLE:SPECIALIST:obs_env]" in sys_text:
            seen_obs_tools.append(list(tools))
            if not any(m.type == "tool" for m in messages):
                return AIMessage(content="", tool_calls=[{"id": "o1", "name": "query_lightning_activity", "args": {"start_time": "2026-06-15T11:45:00", "end_time": "2026-06-15T12:45:00"}}])
            return AIMessage(content="实况查询完毕。")
        return AIMessage(content='{"answer": "全域实况统计完毕 [E1]。", "memory_ops": [], "suggestions": []}')

    out = asyncio.run(MultiAgentEngine(model=ScriptedMultiLLM(handler)).chat(q, "查6月15日11:45到12:45落雷实况", None, {}, uuid4().hex, time.monotonic() + 15))
    assert out["chat"]["status"] == "answered"
    assert "consult_peer_specialist" not in seen_obs_tools[0]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -m pytest tests/m6/test_multi_graph.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `orchestrator.py`, `specialists.py`, `synthesizer.py`, `supervisor_graph.py`, and wire `graph.py` & `planners.py`**

Enforce `ALLOWED_PEER_EDGES` (so `ObservationAgent` never even sees `consult_peer_specialist`, `RiskAssessmentAgent` can only target `obs_env`, and `ActionAndReportAgent` can only target `forecast_risk` or `obs_env`), mandatory `rationale` included in `TraceStep.query_summary` & SSE `agent_status`, resilient fenced-JSON parsing, 1-shot `audit_answer` self-healing loop, and L3/L4 memory packaging (`episodes` + validated `memory_ops`).

- [ ] **Step 4: Run all M6 unit & integration tests**

Run: `.\.venv\Scripts\python.exe -m pytest tests/m6 -v`
Expected: PASS (all legacy + multi-agent tests pass)

- [ ] **Step 5: Commit Task 4**

```powershell
git add src/thunder/agent/multi/orchestrator.py src/thunder/agent/multi/specialists.py src/thunder/agent/multi/synthesizer.py src/thunder/agent/multi/supervisor_graph.py src/thunder/agent/graph.py src/thunder/agent/planners.py tests/m6/test_multi_graph.py
git commit -m "feat(m6): implement causal-DAG multi-agent orchestration, peer consultation, and audit loop"
```

---

### Task 5: HTTP Contracts, Safe SSE `/api/chat/stream`, Memory Management API & OpenAPI Sync

**Files:**
- Modify: `server/contracts/__init__.py`
- Modify: `src/thunder/application/turns.py`
- Modify: `server/routes/sessions.py`
- Modify: `server/runtime.py`
- Modify: `dashboard/src/api.d.ts`
- Modify: `docs/contracts/openapi.json`
- Modify: `tests/server/test_http.py`
- Test: `tests/server/test_chat_stream.py`

**Interfaces:**
- Produces:
  - `POST /api/chat/stream` (`operation_id="chatStream"`): SSE stream with `agent_status` (carrying `rationale`), `tool_step`, post-audit `answer_chunk`, atomic SQLite commit (including L3/L4 memories), and `done` (with `Idempotency-Key` replay & disconnect rollback).
  - `GET /api/memories` (`operation_id="listMemories"`) & `DELETE /api/memories/{memory_id}` (`operation_id="deleteMemory"`): scoped by `X-Session-Id` (and optional `X-Operator-Id`, defaulting to `"default"`), returning `MemoryCenter` (`items: list[MemoryItem]`, `episodes: list[EpisodeItem]`) and `DeletedMemory` (`memory_id: str`, `deleted: bool`).
  - Synced `docs/contracts/openapi.json` and single-line `dashboard/src/api.d.ts` (`35` operations, `34` paths).

- [ ] **Step 1: Write failing HTTP SSE & Memory API tests in `tests/server/test_chat_stream.py` (including Review Focus #5)**

Test: (1) `POST /api/chat/stream` streams `agent_status`, `tool_step`, `answer_chunk`, `done` and persists L4 `memory_ops` into SQLite; (2) retrying with the same `Idempotency-Key` replays `done` with 0 additional LLM calls; (3) `GET /api/memories` returns persisted L4 memories & L3 episodes across a brand-new `session_id`, and `DELETE /api/memories/{memory_id}` soft-deletes the item.

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -m pytest tests/server/test_chat_stream.py -v`
Expected: FAIL (404 on `/api/chat/stream` and `/api/memories`)

- [ ] **Step 3: Implement endpoints, wire 4-tier memory recall/commit in `turns.py`, and sync OpenAPI + `api.d.ts`**

Wire `store.recall_memories(...)` before `agent.chat(...)` and pass `episodes` + `memory_ops` into `store.commit(...)` in `turns.py` (both sync `execute` and streaming `execute_stream`). Add `chatStream`, `listMemories`, and `deleteMemory` in `server/routes/sessions.py`, advertise them in `server/runtime.py`, update `server/contracts/__init__.py` & single-line `dashboard/src/api.d.ts`, update `tests/server/test_http.py::test_openapi` (`35` operations / `34` paths, `op in ("replay", "chatStream")`), and run `.\.venv\Scripts\python.exe scripts/export_openapi.py`.

- [ ] **Step 4: Run full server test suite**

Run: `.\.venv\Scripts\python.exe -m pytest tests/server -v`
Expected: PASS (all `tests/server` tests green including `test_openapi`)

- [ ] **Step 5: Commit Task 5**

```powershell
git add server/contracts/__init__.py src/thunder/application/turns.py server/routes/sessions.py server/runtime.py dashboard/src/api.d.ts docs/contracts/openapi.json tests/server/test_http.py tests/server/test_chat_stream.py
git commit -m "feat(server): add verified SSE chat stream, enterprise memory API, and OpenAPI sync"
```

---

### Task 6: Frontend Multi-Agent Timeline, Memory Center Drawer, Safe Markdown & Smart Chips

**Files:**
- Create: `dashboard/src/markdown.ts`
- Modify: `dashboard/src/useAssistant.ts`
- Modify: `dashboard/src/Assistant.vue`
- Modify: `dashboard/src/ToolEvidence.vue`
- Modify: `dashboard/tests/test_dashboard.py`
- Modify: `dashboard/tests/test_server_e2e.py`

**Interfaces:**
- Produces:
  - `renderSafeMarkdown(text: string): string` (XSS-escaped HTML + headings, bold, lists, GFM tables, clickable `[E*]/[M*]/[R*]` pills)
  - `🧠 记忆库` view in `Assistant.vue` calling `GET /api/memories` and `DELETE /api/memories/{id}` to inspect & delete persistent L4 memories and view L3 episodic summaries
  - Live SSE collaboration bar showing specialist badges, DAG peer consultation (`🤝`), and dispatch `rationale` (active when `meta.planner === "llm" && has("chatStream")`; `rule` mode stays on `POST /api/chat` keeping existing `test_server_e2e.py` untouched)
  - One-click `SuggestionChip` bar (including `[📍 按当前大屏时刻查询]` via `board_hint`).

- [ ] **Step 1: Add failing frontend unit tests in `dashboard/tests/test_dashboard.py`**

Assert XSS escaping + GFM table + `data-cite` pill rendering in `markdown.ts`, `memories` management + SSE stream reader in `useAssistant.ts`, and `记忆库` drawer + citation click wiring in `Assistant.vue` / `ToolEvidence.vue`.

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -m pytest dashboard/tests/test_dashboard.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `markdown.ts` and upgrade `useAssistant.ts`, `Assistant.vue`, `ToolEvidence.vue`, then build frontend**

Implement all UI components, run `npm --prefix dashboard run build` (`vue-tsc --noEmit && vite build`), and add an LLM-mode SSE + Memory Center Playwright test to `dashboard/tests/test_server_e2e.py` without altering existing `rule`-mode tests.

- [ ] **Step 4: Verify frontend build and tests**

Run: `npm --prefix dashboard run build; if ($LASTEXITCODE -eq 0) { .\.venv\Scripts\python.exe -m pytest dashboard/tests/test_dashboard.py -v }`
Expected: PASS

- [ ] **Step 5: Commit Task 6**

```powershell
git add dashboard/src/markdown.ts dashboard/src/useAssistant.ts dashboard/src/Assistant.vue dashboard/src/ToolEvidence.vue dashboard/tests/test_dashboard.py dashboard/tests/test_server_e2e.py
git commit -m "feat(dashboard): add persistent Memory Center drawer, SSE multi-agent timeline, and Markdown citation UI"
```

---

### Task 7: Dual-Mode M6 Evaluation Harness & Real DeepSeek `202606-v2` Release Verification

**Files:**
- Modify: `scripts/06_eval_m6_agent.py`
- Modify: `docs/M6与C侧1.1.0实施与验收记录.md`
- Publish (via `--suite release`): `results/agent_trace.json`, `results/agent_eval.md`, `results/risk_report.md`

- [ ] **Step 1: Extend `scripts/06_eval_m6_agent.py` with `planner == "llm"` Multi-Agent & Persistent Memory evaluation branch**

Keep `self.planner == "rule"` 100% untouched. Under `self.planner == "llm"`, evaluate `AQ1–AQ9` plus multi-turn coreference/relative-time, cross-session L4 persistent memory recall, multi-line comparison, mixed guardrail separation, and causal-DAG call rationality (`rationale` presence & zero duplicate tool queries).

- [ ] **Step 2: Run full repository offline pytest suite**

Run: `.\.venv\Scripts\python.exe -m pytest -q -ra tests/server tests/m6 tests/test_core_utils.py tests/test_backend_routes.py realtime/test_replay.py dashboard/tests/test_dashboard.py`
Expected: 100% PASS, 0 regressions.

- [ ] **Step 3: Probe real DeepSeek endpoint and run `--planner llm --suite release` on `202606-v2`**

Run:
```powershell
.\.venv\Scripts\python.exe scripts/lightning_agent.py --planner llm --probe
.\.venv\Scripts\python.exe scripts/06_eval_m6_agent.py --planner llm --suite release
```
Expected: Probe passes; release suite passes all cases and atomically writes `results/agent_trace.json`, `results/agent_eval.md`, and `results/risk_report.md`.

- [ ] **Step 4: Update `docs/M6与C侧1.1.0实施与验收记录.md` and commit Task 7**

```powershell
git add scripts/06_eval_m6_agent.py docs/M6与C侧1.1.0实施与验收记录.md results/agent_trace.json results/agent_eval.md results/risk_report.md
git commit -m "feat(m6): complete multi-agent & enterprise memory evaluation on 202606-v2"
```
