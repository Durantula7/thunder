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
