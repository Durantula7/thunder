"""Enterprise 4-tier SQLite persistent memory, Fact-Memory Firewall, and FactLedger state tests."""

from __future__ import annotations

import sqlite3
import time
from contextlib import closing
from pathlib import Path

import pytest

from thunder.agent.multi.memory import (
    format_recalled_memories,
    load_session_memory,
    prepare_turn_memory_updates,
    resolve_relative_time,
    scrub_user_message,
    update_memory_from_turn,
    validate_memory_ops,
)
from thunder.agent.multi.state import (
    AnchorState,
    DialogueDigest,
    EntityBlackboard,
    FactEntry,
    FactLedger,
    LongTermMemoryOp,
    OrchestrationPlan,
    RecalledMemoryBundle,
    SessionMemoryV2,
    SpecialistTask,
    SuggestionChip,
    TurnDigest,
)
from thunder.storage.sqlite import AgentStore


def test_migration_002_persists_across_restarts_and_supersedes_conflicting_topics(tmp_path: Path):
    # Review Focus #1: Supersede chain + cross-session persistence across new AgentStore instances
    db_path = tmp_path / "enterprise.sqlite3"
    store = AgentStore(db_path)

    with closing(sqlite3.connect(db_path)) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 3
        versions = [r[0] for r in db.execute("SELECT version FROM schema_migrations ORDER BY version")]
        assert versions == [1, 2, 3]

    lease1 = store.reserve("chat", "202606-v2", "req-1", session_id="sess-1", payload={"message": "m1"}, key="k1")
    store.commit(
        lease1,
        trace_id="tr-1",
        result={
            "chat": {"status": "answered", "planner": "llm", "request_id": "req-1"},
            "state": {"schema_version": 2, "context_version": "202606-v2"},
            "calls": [],
            "evidence": [],
            "steps": [],
        },
        deadline=time.monotonic() + 5,
        elapsed_ms=10,
        message="我主要负责 FDR-05 和 FDR-07",
        memory_ops=[
            {
                "kind": "watchlist",
                "topic_key": "watchlist:primary_lines",
                "content": "重点关注线路 FDR-05、FDR-07",
                "line_ids": ["FDR-05", "FDR-07"],
                "importance": 5,
            }
        ],
        episodes=[
            {
                "turn_start": 1,
                "turn_end": 1,
                "time_anchor": "2026-06-15T12:45:00",
                "line_ids": ["FDR-05"],
                "summary_text": "排查了 6月15日12:45 FDR-05 红色风险",
            }
        ],
    )

    # Simulate process restart + new session_id="sess-2" updating the same topic_key
    restarted = AgentStore(db_path)
    recalled = restarted.recall_memories("default", line_ids=["FDR-05"])
    assert len(recalled["long_term"]) == 1 and "FDR-07" in recalled["long_term"][0]["content"]
    assert len(recalled["episodes"]) == 1 and "红色风险" in recalled["episodes"][0]["summary_text"]
    first_mem_id = recalled["long_term"][0]["memory_id"]

    lease2 = restarted.reserve("chat", "202606-v2", "req-2", session_id="sess-2", payload={"message": "m2"}, key="k2")
    restarted.commit(
        lease2,
        trace_id="tr-2",
        result={
            "chat": {"status": "answered", "planner": "llm", "request_id": "req-2"},
            "state": {"schema_version": 2, "context_version": "202606-v2"},
            "calls": [],
            "evidence": [],
            "steps": [],
        },
        deadline=time.monotonic() + 5,
        elapsed_ms=10,
        message="以后改盯 FDR-01",
        memory_ops=[
            {
                "kind": "watchlist",
                "topic_key": "watchlist:primary_lines",
                "content": "重点关注线路改为 FDR-01",
                "line_ids": ["FDR-01"],
                "importance": 5,
            }
        ],
    )
    listed = restarted.list_memories("default")
    active = listed["items"]
    assert len(active) == 1 and "FDR-01" in active[0]["content"]
    assert len(listed["episodes"]) == 1
    second_mem_id = active[0]["memory_id"]
    assert second_mem_id != first_mem_id

    # Verify superseded audit chain in SQLite
    with closing(sqlite3.connect(db_path)) as db:
        old_row = db.execute(
            "SELECT status, superseded_by FROM memory_long_term WHERE memory_id=?",
            (first_mem_id,),
        ).fetchone()
        assert old_row == ("superseded", second_mem_id)

    deleted = restarted.delete_memory(second_mem_id, "default")
    assert deleted["deleted"] is True and restarted.list_memories("default")["items"] == []
    assert restarted.delete_memory(second_mem_id, "default")["deleted"] is False


def test_migration_from_v1_creates_backup_and_upgrades_cleanly(tmp_path: Path):
    db_path = tmp_path / "legacy.sqlite3"
    mig_001 = Path(__file__).resolve().parents[2] / "src" / "thunder" / "storage" / "migrations" / "001.sql"
    with closing(sqlite3.connect(db_path)) as db:
        db.executescript(mig_001.read_text("utf-8"))
        assert db.execute("PRAGMA user_version").fetchone()[0] == 1

    store = AgentStore(db_path)
    backups = list(tmp_path.glob("legacy.1.*.sqlite3"))
    assert len(backups) == 1
    assert store.list_memories("default") == {"items": [], "episodes": []}


def test_fact_memory_firewall_blocks_transient_risk_scores_and_secrets():
    # Review Focus #1: transient computed risk scores, stroke counts, or API keys must never enter L4 long-term memory
    raw_ops = [
        LongTermMemoryOp(kind="domain_note", topic_key="score:fdr05", content="FDR-05 风险分 0.6772，落雷 3101 次"),
        LongTermMemoryOp(kind="domain_note", topic_key="note:prob", content="FDR-07 概率均值 0.4120，正闪 12 次"),
        LongTermMemoryOp(kind="domain_note", topic_key="note:amp", content="FDR-05 最大电流幅值 88.5 kA"),
        LongTermMemoryOp(kind="preference", topic_key="pref:style", content="回答优先使用对比表格，key=sk-secret999"),
        LongTermMemoryOp(
            kind="domain_note",
            topic_key="note:FDR-05:grounding",
            content="FDR-05 东段刚完成接地整改，归档于 D:\\thunder\\secret\\ops.txt",
            line_ids=["FDR-05"],
            importance=4,
        ),
    ]
    safe = validate_memory_ops(raw_ops)
    assert len(safe) == 2
    assert safe[0]["topic_key"] == "pref:style" and "sk-secret" not in safe[0]["content"]
    assert "对比表格" in safe[0]["content"]
    assert safe[1]["topic_key"] == "note:FDR-05:grounding"
    assert "D:\\thunder" not in safe[1]["content"] and "接地整改" in safe[1]["content"]


def test_scrub_user_message_preserves_product_codes_while_hiding_secrets():
    raw = "查 near/1 和 h1x24/0 下 FDR-05，api_key=abc123xyz sk-live_998877 路径 C:\\Users\\admin\\key.pem"
    cleaned = scrub_user_message(raw)
    assert "near/1" in cleaned and "h1x24/0" in cleaned and "FDR-05" in cleaned
    assert "abc123xyz" not in cleaned
    assert "sk-live_998877" not in cleaned
    assert "C:\\Users" not in cleaned


def test_failed_commit_rolls_back_long_term_and_episodic_memories_atomically(tmp_path: Path):
    # Review Focus #5: atomic rollback of L1/L2/L3/L4 with traces & messages
    store = AgentStore(tmp_path / "rollback.sqlite3")
    lease = store.reserve("chat", "v2", "req-rb", session_id="s-rb", payload={"message": "q"}, key="k-rb")
    with closing(sqlite3.connect(store.path)) as db:
        db.execute(
            "CREATE TRIGGER fail_req BEFORE UPDATE ON requests WHEN NEW.state='done' "
            "BEGIN SELECT RAISE(FAIL,'boom'); END"
        )
        with pytest.raises(sqlite3.IntegrityError):
            store.commit(
                lease,
                trace_id="tr-rb",
                result={
                    "chat": {"status": "answered", "planner": "llm", "request_id": "req-rb"},
                    "state": {"schema_version": 2, "context_version": "v2"},
                    "calls": [],
                    "evidence": [],
                    "steps": [],
                },
                deadline=time.monotonic() + 5,
                elapsed_ms=5,
                message="q",
                memory_ops=[
                    {"kind": "preference", "topic_key": "t1", "content": "简洁汇报", "line_ids": [], "importance": 3}
                ],
                episodes=[{"turn_start": 1, "turn_end": 1, "time_anchor": None, "line_ids": [], "summary_text": "ep1"}],
            )
        assert db.execute("SELECT count(*) FROM memory_long_term").fetchone()[0] == 0
        assert db.execute("SELECT count(*) FROM memory_episodes").fetchone()[0] == 0


def test_v2_version_switch_preserves_anchors_and_digest_but_clears_blackboard(tmp_path: Path):
    store = AgentStore(tmp_path / "ver_switch.sqlite3")
    lease1 = store.reserve("chat", "202606-v1", "r1", session_id="sv2", payload={"message": "q1"}, key="k1")
    v2_state = SessionMemoryV2(
        context_version="202606-v1",
        confirmed={"line_id": "FDR-05"},
        anchors=AnchorState(time_anchor="2026-06-15T12:45:00", frame_id=1395, product="near", head=1),
        blackboard=EntityBlackboard(
            version="202606-v1",
            frame_id=1395,
            focus_lines=["FDR-05"],
            top_ranked_lines=["FDR-05", "FDR-07"],
            line_levels={"FDR-05": "red"},
            hot_cells=[1200],
        ),
        dialogue_digest=DialogueDigest(
            rolling_summary="早期摘要",
            recent_turns=[TurnDigest(turn=1, user="查FDR-05", intent="risk", scope="FDR-05", takeaway="红色")],
        ),
    ).model_dump()
    store.commit(
        lease1,
        trace_id="tr-v1",
        result={
            "chat": {"status": "answered", "planner": "llm", "request_id": "r1"},
            "state": v2_state,
            "calls": [],
            "evidence": [],
            "steps": [],
        },
        deadline=time.monotonic() + 5,
        elapsed_ms=5,
        message="q1",
    )

    lease2 = store.reserve("chat", "202606-v2", "r2", session_id="sv2", payload={"message": "q2"}, key="k2")
    assert lease2.state["schema_version"] == 2
    assert lease2.state["context_version"] == "202606-v2"
    assert lease2.state["anchors"]["time_anchor"] == "2026-06-15T12:45:00"
    assert lease2.state["dialogue_digest"]["rolling_summary"] == "早期摘要"
    assert lease2.state["blackboard"]["top_ranked_lines"] == []
    assert lease2.state["blackboard"]["line_levels"] == {}
    assert lease2.state["blackboard"]["version"] == "202606-v2"
    store.abandon(lease2)


def test_resolve_relative_time_strictly_within_202606_never_uses_wall_clock():
    # Without anchor, "现在" / "今天" / "前两小时" must never use host wall clock (2027)
    no_anchor = resolve_relative_time("现在哪条线风险最高？", None)
    assert no_anchor["time_anchor"] is None
    assert no_anchor["needs_anchor"] is True

    # Forward / backward relative offsets from an anchor
    fwd = resolve_relative_time("往后推 3 小时看看", "2026-06-15T12:45:00")
    assert fwd["time_anchor"] == "2026-06-15T15:45:00" and not fwd["out_of_bounds"]

    obs_back = resolve_relative_time("前两小时落雷情况", "2026-06-15T12:45:00")
    assert obs_back["obs_window"] == ["2026-06-15T10:45:00", "2026-06-15T12:45:00"]

    yesterday = resolve_relative_time("昨天同一时刻呢", "2026-06-15T12:45:00")
    assert yesterday["time_anchor"] == "2026-06-14T12:45:00"

    tomorrow = resolve_relative_time("明天同一时刻", "2026-06-15T12:45:00")
    assert tomorrow["time_anchor"] == "2026-06-16T12:45:00"

    clock_inherit = resolve_relative_time("下午2点半呢", "2026-06-15T12:45:00")
    assert clock_inherit["time_anchor"] == "2026-06-15T14:30:00"

    future_win = resolve_relative_time("换成未来 1 小时预报", "2026-06-15T12:45:00")
    assert future_win["time_anchor"] == "2026-06-15T12:45:00"

    next_fr = resolve_relative_time("下一帧风险如何", "2026-06-15T12:45:00")
    assert next_fr["time_anchor"] == "2026-06-15T13:00:00"

    prev_day = resolve_relative_time("前一天同一时刻", "2026-06-15T12:45:00")
    assert prev_day["time_anchor"] == "2026-06-14T12:45:00"

    # Boundary violations outside [2026-06-01, 2026-07-01)
    oob_low = resolve_relative_time("昨天同一时刻", "2026-06-01T08:00:00")
    assert oob_low["time_anchor"] is None and oob_low["out_of_bounds"] is True

    oob_high = resolve_relative_time("往后推 3 小时", "2026-06-30T22:00:00")
    assert oob_high["time_anchor"] is None and oob_high["out_of_bounds"] is True

    oob_2027 = resolve_relative_time("查 2027-01-02 12:00 的风险", None)
    assert oob_2027["time_anchor"] is None and oob_2027["out_of_bounds"] is True

    explicit = resolve_relative_time("查 6月15日 12:45 风险", None)
    assert explicit["time_anchor"] == "2026-06-15T12:45:00"


def test_sliding_6_turn_window_compaction_blackboard_and_fact_ledger():
    assert prepare_turn_memory_updates is update_memory_from_turn
    mem = load_session_memory({"confirmed": {"line_id": "FDR-05", "time": "2026-06-15T12:45:00"}}, "202606-v2")
    assert mem.schema_version == 2
    assert mem.anchors.time_anchor == "2026-06-15T12:45:00"

    state_dict = mem.model_dump()
    all_episodes = []
    for turn in range(1, 8):
        ledger = FactLedger("202606-v2")
        plan = OrchestrationPlan(
            route="dispatch",
            intent_label="rank_lines" if turn == 1 else "line_risk",
            time_anchor=f"2026-06-{14 + turn:02d}T12:45:00",
            product="near",
            head=1,
            line_ids=["FDR-05"] if turn == 1 else ["FDR-02"],
            tasks=[SpecialistTask(specialist="forecast_risk", rationale="定级评估", goal="评估风险")],
        )
        if turn == 1:
            entry = ledger.register(
                tool="rank_all_lines",
                agent="forecast_risk",
                query={"time": "2026-06-15T12:45:00", "top_n": 10},
                sources=["manifest.json", "tables/lines.parquet"],
                summary="全榜分布红1橙1蓝8",
                data={
                    "frame_id": 1395,
                    "model_version": "st-unet-v2",
                    "rank": [
                        {"line_id": f"FDR-{i:02d}", "risk_score": round(0.7 - i * 0.06, 4), "risk_level": "red" if i == 1 else "orange" if i == 2 else "blue"}
                        for i in range(1, 11)
                    ],
                },
            )
            assert isinstance(entry, FactEntry) and entry.evidence_id == "E1"
            assert ledger.find_cached("rank_all_lines", {"top_n": 10, "time": "2026-06-15T12:45:00"}) is entry
        else:
            ledger.register(
                tool="lookup_measures_and_regulations",
                agent="action_report",
                query={"line_id": "FDR-02", "risk_level": "orange"},
                sources=["tables/measures_library.parquet"],
                summary="推荐 M001",
                data={"items": [{"measure_id": "M001", "reg_ids": ["R001"]}, {"measure_id": "M006", "reg_ids": ["R002"]}]},
                regulations=[{"reg_id": "R001", "title": "规程1", "code": "DL/T-1"}],
            )
            assert "M001" in ledger.allowed_measures and "M006" not in ledger.allowed_measures
            assert "R001" in ledger.allowed_regs

        pkg = update_memory_from_turn(
            state_dict,
            version="202606-v2",
            turn_no=turn,
            user_message=f"第{turn}轮提问",
            plan=plan,
            ledger=ledger,
            answer_text=f"第{turn}轮结论摘要",
            raw_memory_ops=[SuggestionChip(label="x", message="y").model_dump()] if False else [],
        )
        state_dict = pkg["state"]
        if turn == 1:
            assert state_dict["blackboard"]["top_ranked_lines"] == ["FDR-01", "FDR-02", "FDR-03"]
            assert state_dict["blackboard"]["bottom_ranked_line"] == "FDR-10"
            assert state_dict["blackboard"]["lines_by_level"]["red"] == ["FDR-01"]
            assert pkg["episodes"] == []
        if turn <= 6:
            assert len(state_dict["dialogue_digest"]["recent_turns"]) == turn
        else:
            assert len(state_dict["dialogue_digest"]["recent_turns"]) == 6
            assert state_dict["dialogue_digest"]["recent_turns"][0]["turn"] == 2
            assert "第1轮" in state_dict["dialogue_digest"]["rolling_summary"]
            assert len(pkg["episodes"]) == 1
            ep = pkg["episodes"][0]
            assert ep["turn_start"] == 1 and ep["turn_end"] == 1
            assert ep["time_anchor"] == "2026-06-15T12:45:00"
            assert "FDR-05" in ep["line_ids"]
            all_episodes.extend(pkg["episodes"])

    assert len(all_episodes) == 1
    bundle = RecalledMemoryBundle(long_term=[], episodes=all_episodes)
    assert len(bundle.episodes) == 1
    formatted = format_recalled_memories(bundle)
    assert "<historical_episode" in formatted


def test_fact_ledger_draft_report_and_hit_count_tracking(tmp_path: Path):
    ledger = FactLedger("202606-v2")
    draft = {
        "report_id": "rep-001",
        "frame_id": 1395,
        "markdown": "# 报告\n采取 M001 措施，依据 R001。[E1][E5]",
        "evidence": [
            {"id": f"E{i}", "tool": "compile_warning_report", "source": "manifest.json", "reg_ids": ["R001"] if i == 5 else []}
            for i in range(1, 6)
        ],
    }
    e1 = ledger.register(
        tool="compile_warning_report",
        agent="action_report",
        query={"time": "2026-06-15T12:45:00", "top_n": 5},
        sources=["manifest.json"],
        summary="已编制五段式报告",
        data={"report_id": "rep-001"},
        draft_report=draft,
    )
    assert e1.evidence_id == "E1"
    assert ledger.draft_report == draft
    assert len(ledger.public_evidence) == 5
    assert "M001" in ledger.allowed_measures and "R001" in ledger.allowed_regs
    assert len(ledger.trace_steps) == 1 and len(ledger.raw_calls) == 1

    # Next entry after 5-evidence draft report avoids ID collision
    e6 = ledger.register(
        tool="lookup_line_profile",
        agent="action_report",
        query={"line_ids": ["FDR-05"]},
        sources=["tables/lines.parquet"],
        summary="FDR-05 台账",
        data={"items": [{"line_id": "FDR-05", "tower_count": 20}]},
    )
    assert e6.evidence_id == "E6"
    assert ledger.line_metrics["FDR-05"]["tower_count"] == 20

    # Verify hit_count increment on recalled memories during commit
    store = AgentStore(tmp_path / "hits.sqlite3")
    l1 = store.reserve("chat", "202606-v2", "r1", session_id="s1", payload={"message": "m1"}, key="k1")
    store.commit(
        l1,
        trace_id="t1",
        result={"chat": {"status": "answered", "planner": "llm", "request_id": "r1"}, "state": {}, "calls": [], "evidence": [], "steps": []},
        deadline=time.monotonic() + 5,
        elapsed_ms=5,
        message="m1",
        memory_ops=[{"kind": "preference", "topic_key": "pref:table", "content": "表格输出", "line_ids": [], "importance": 4}],
    )
    mem_id = store.list_memories("default")["items"][0]["memory_id"]
    l2 = store.reserve("chat", "202606-v2", "r2", session_id="s1", payload={"message": "m2"}, key="k2")
    store.commit(
        l2,
        trace_id="t2",
        result={
            "chat": {"status": "answered", "planner": "llm", "request_id": "r2", "memories_used": [mem_id]},
            "state": {},
            "calls": [],
            "evidence": [],
            "steps": [],
        },
        deadline=time.monotonic() + 5,
        elapsed_ms=5,
        message="m2",
    )
    with closing(sqlite3.connect(store.path)) as db:
        hit_count, last_acc = db.execute(
            "SELECT hit_count, last_accessed_at FROM memory_long_term WHERE memory_id=?",
            (mem_id,),
        ).fetchone()
        assert hit_count == 1 and last_acc is not None

