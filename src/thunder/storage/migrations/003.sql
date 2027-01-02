ALTER TABLE sessions ADD COLUMN operator_id TEXT NOT NULL DEFAULT 'default';
ALTER TABLE sessions ADD COLUMN title TEXT NOT NULL DEFAULT '';
ALTER TABLE sessions ADD COLUMN preview_text TEXT NOT NULL DEFAULT '';
ALTER TABLE sessions ADD COLUMN turn_count INTEGER NOT NULL DEFAULT 0;
ALTER TABLE sessions ADD COLUMN report_count INTEGER NOT NULL DEFAULT 0;
ALTER TABLE sessions ADD COLUMN latest_report_id TEXT;
ALTER TABLE sessions ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0;
ALTER TABLE sessions ADD COLUMN deleted_at TEXT;

CREATE INDEX idx_sessions_history ON sessions(
    operator_id,
    deleted_at,
    pinned DESC,
    updated_at DESC,
    session_id DESC
);

UPDATE sessions
SET operator_id = COALESCE(
        (
            SELECT me.principal_id
            FROM memory_episodes me
            WHERE me.session_id = sessions.session_id
            ORDER BY me.created_at DESC
            LIMIT 1
        ),
        'default'
    ),
    turn_count = (
        SELECT COUNT(*)
        FROM messages m
        WHERE m.session_id = sessions.session_id
    ),
    report_count = (
        SELECT COUNT(*)
        FROM reports r
        WHERE r.session_id = sessions.session_id
    ),
    latest_report_id = (
        SELECT r.report_id
        FROM reports r
        WHERE r.session_id = sessions.session_id
        ORDER BY r.created_at DESC, r.report_id DESC
        LIMIT 1
    ),
    title = CASE
        WHEN EXISTS (SELECT 1 FROM messages m WHERE m.session_id = sessions.session_id) THEN
            SUBSTR(
                TRIM(
                    REPLACE(
                        REPLACE(
                            (
                                SELECT m.message
                                FROM messages m
                                WHERE m.session_id = sessions.session_id
                                ORDER BY m.turn_no ASC
                                LIMIT 1
                            ),
                            CHAR(13),
                            ' '
                        ),
                        CHAR(10),
                        ' '
                    )
                ),
                1,
                22
            )
        WHEN EXISTS (SELECT 1 FROM reports r WHERE r.session_id = sessions.session_id) THEN
            SUBSTR(
                '预警报告 ' || REPLACE(
                    SUBSTR(
                        (
                            SELECT r.frame_time
                            FROM reports r
                            WHERE r.session_id = sessions.session_id
                            ORDER BY r.created_at DESC, r.report_id DESC
                            LIMIT 1
                        ),
                        1,
                        16
                    ),
                    'T',
                    ' '
                ),
                1,
                22
            )
        ELSE ''
    END,
    preview_text = CASE
        WHEN EXISTS (SELECT 1 FROM messages m WHERE m.session_id = sessions.session_id) THEN
            SUBSTR(
                TRIM(
                    REPLACE(
                        REPLACE(
                            (
                                SELECT m.message
                                FROM messages m
                                WHERE m.session_id = sessions.session_id
                                ORDER BY m.turn_no DESC
                                LIMIT 1
                            ),
                            CHAR(13),
                            ' '
                        ),
                        CHAR(10),
                        ' '
                    )
                ),
                1,
                60
            )
        WHEN EXISTS (SELECT 1 FROM reports r WHERE r.session_id = sessions.session_id) THEN
            SUBSTR(
                '预警报告 ' || REPLACE(
                    SUBSTR(
                        (
                            SELECT r.frame_time
                            FROM reports r
                            WHERE r.session_id = sessions.session_id
                            ORDER BY r.created_at DESC, r.report_id DESC
                            LIMIT 1
                        ),
                        1,
                        16
                    ),
                    'T',
                    ' '
                ),
                1,
                60
            )
        ELSE ''
    END;

INSERT INTO schema_migrations(version) VALUES (3);
PRAGMA user_version=3;
