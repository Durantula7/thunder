CREATE TABLE schema_migrations (
    version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE sessions (
    session_id TEXT PRIMARY KEY,
    revision INTEGER NOT NULL DEFAULT 0,
    context_version TEXT NOT NULL,
    state_json TEXT NOT NULL DEFAULT '{}',
    active_request_id TEXT,
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE requests (
    request_id TEXT PRIMARY KEY,
    scope TEXT NOT NULL, operation TEXT NOT NULL,
    idem_key TEXT, client_message_id TEXT, payload_hash TEXT NOT NULL,
    source_version TEXT NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('running','retryable','done')),
    lease_token TEXT, expires_at REAL, http_status INTEGER,
    response_json TEXT, created_at TEXT NOT NULL,
    UNIQUE (scope, operation, idem_key), UNIQUE (scope, client_message_id)
);
CREATE INDEX pending ON requests(expires_at) WHERE state='running';
CREATE TABLE traces (
    trace_id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions,
    request_id TEXT UNIQUE NOT NULL REFERENCES requests,
    version TEXT NOT NULL, planner TEXT, operation TEXT NOT NULL, status TEXT NOT NULL,
    iterations INTEGER NOT NULL, model_calls INTEGER NOT NULL, elapsed_ms REAL NOT NULL,
    steps_json TEXT NOT NULL, created_at TEXT NOT NULL,
    UNIQUE (session_id,trace_id)
);
CREATE TABLE tool_calls (
    trace_id TEXT NOT NULL REFERENCES traces, ordinal INTEGER NOT NULL,
    call_id TEXT NOT NULL, record_json TEXT NOT NULL, PRIMARY KEY(trace_id,ordinal)
);
CREATE TABLE evidence (
    trace_id TEXT NOT NULL REFERENCES traces, ordinal INTEGER NOT NULL,
    evidence_id TEXT NOT NULL, record_json TEXT NOT NULL, PRIMARY KEY(trace_id,ordinal)
);
CREATE TABLE messages (
    message_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, turn_no INTEGER NOT NULL,
    message TEXT NOT NULL, response_json TEXT NOT NULL, trace_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY(session_id, trace_id) REFERENCES traces(session_id,trace_id),
    UNIQUE(session_id,turn_no)
);
CREATE TABLE reports (
    report_id TEXT PRIMARY KEY, session_id TEXT NOT NULL,
    business_key TEXT NOT NULL, version TEXT NOT NULL, frame_time TEXT NOT NULL,
    frame_id INTEGER NOT NULL, product TEXT NOT NULL, head INTEGER NOT NULL, model_version TEXT NOT NULL,
    top_n INTEGER NOT NULL, trace_id TEXT NOT NULL, snapshot_json TEXT NOT NULL, created_at TEXT NOT NULL,
    FOREIGN KEY(session_id,trace_id) REFERENCES traces(session_id,trace_id),
    UNIQUE(session_id,business_key)
);
CREATE INDEX reports_by_session ON reports(session_id,created_at DESC,report_id DESC);
INSERT INTO schema_migrations(version) VALUES (1);
PRAGMA user_version=1;
