-- Trainee Support Agent schema (Postgres + pgvector).
-- {DIM} is replaced with the embedder's dimension at migrate time.
-- app/db.py translates this file for the SQLite dev fallback.

CREATE EXTENSION IF NOT EXISTS vector;

-- Every trainee or tutor message the bot has seen in a watched channel.
CREATE TABLE IF NOT EXISTS messages (
    id            BIGSERIAL PRIMARY KEY,
    channel       TEXT NOT NULL,
    ts            TEXT NOT NULL,
    thread_ts     TEXT,
    user_id       TEXT,
    text          TEXT NOT NULL DEFAULT '',
    files_json    TEXT NOT NULL DEFAULT '[]',
    is_tutor      BOOLEAN NOT NULL DEFAULT FALSE,
    is_top_level  BOOLEAN NOT NULL DEFAULT TRUE,
    embedding     vector({DIM}),
    created_at    DOUBLE PRECISION NOT NULL,
    UNIQUE (channel, ts)
);
CREATE INDEX IF NOT EXISTS messages_created_idx ON messages (created_at);

-- Work queue: keeps model calls off the Slack request.
CREATE TABLE IF NOT EXISTS jobs (
    id          BIGSERIAL PRIMARY KEY,
    kind        TEXT NOT NULL,
    payload     TEXT NOT NULL DEFAULT '{}',
    status      TEXT NOT NULL DEFAULT 'queued',   -- queued | running | done | failed
    attempts    INTEGER NOT NULL DEFAULT 0,
    run_after   DOUBLE PRECISION NOT NULL,
    last_error  TEXT,
    created_at  DOUBLE PRECISION NOT NULL,
    updated_at  DOUBLE PRECISION NOT NULL
);
CREATE INDEX IF NOT EXISTS jobs_status_idx ON jobs (status, run_after);

CREATE TABLE IF NOT EXISTS classifications (
    id                  BIGSERIAL PRIMARY KEY,
    message_id          BIGINT NOT NULL REFERENCES messages(id),
    is_question         BOOLEAN NOT NULL,
    question_confidence DOUBLE PRECISION NOT NULL,
    category            TEXT NOT NULL,
    category_confidence DOUBLE PRECISION NOT NULL,
    topic               TEXT NOT NULL DEFAULT '',
    suggested_channel   TEXT,
    channel_confidence  DOUBLE PRECISION NOT NULL DEFAULT 0,
    fits_multiple       BOOLEAN NOT NULL DEFAULT FALSE,
    misplaced_target    TEXT,             -- channel id it belongs in, when posted in the wrong one
    model               TEXT,
    prompt_version      TEXT,
    created_at          DOUBLE PRECISION NOT NULL
);
CREATE INDEX IF NOT EXISTS classifications_msg_idx ON classifications (message_id);

-- kind: answer | routing | escalation | flood
-- status: pending | approved | edited | rejected | taken | expired
--         | auto_posted | retracted | useful | not_useful | dismissed
CREATE TABLE IF NOT EXISTS drafts (
    id              BIGSERIAL PRIMARY KEY,
    message_id      BIGINT REFERENCES messages(id),
    flood_cluster_id BIGINT,
    kind            TEXT NOT NULL,
    category        TEXT NOT NULL,
    level_at_create INTEGER NOT NULL DEFAULT 0,
    text            TEXT NOT NULL DEFAULT '',
    final_text      TEXT,
    sources         TEXT NOT NULL DEFAULT '[]',
    confidence      DOUBLE PRECISION NOT NULL DEFAULT 0,
    target_channel  TEXT,
    status          TEXT NOT NULL DEFAULT 'pending',
    reject_reason   TEXT,
    reviewer        TEXT,
    card_channel    TEXT,
    card_ts         TEXT,
    posted_ts       TEXT,
    model           TEXT,
    prompt_version  TEXT,
    created_at      DOUBLE PRECISION NOT NULL,
    reviewed_at     DOUBLE PRECISION
);
CREATE INDEX IF NOT EXISTS drafts_status_idx ON drafts (status, created_at);

-- Index over memory/ markdown. The files are the source of truth.
CREATE TABLE IF NOT EXISTS memory_chunks (
    id           BIGSERIAL PRIMARY KEY,
    source_path  TEXT NOT NULL,
    chunk_no     INTEGER NOT NULL DEFAULT 0,
    kind         TEXT NOT NULL,          -- facts | answers
    category     TEXT,
    title        TEXT NOT NULL DEFAULT '',
    text         TEXT NOT NULL,
    url          TEXT,
    dated        TEXT,
    content_hash TEXT NOT NULL,
    embedding    vector({DIM}) NOT NULL,
    updated_at   DOUBLE PRECISION NOT NULL,
    UNIQUE (source_path, chunk_no)
);

CREATE TABLE IF NOT EXISTS categories (
    name       TEXT PRIMARY KEY,
    level      INTEGER NOT NULL,
    approved   INTEGER NOT NULL DEFAULT 0,   -- approved with no edit
    edited     INTEGER NOT NULL DEFAULT 0,   -- approved after an edit
    rejected   INTEGER NOT NULL DEFAULT 0,
    useful     INTEGER NOT NULL DEFAULT 0,   -- shadow-mode marks
    not_useful INTEGER NOT NULL DEFAULT 0,
    retracted  INTEGER NOT NULL DEFAULT 0,
    updated_at DOUBLE PRECISION NOT NULL
);

-- status: open | carded | approved | dismissed
CREATE TABLE IF NOT EXISTS flood_clusters (
    id          BIGSERIAL PRIMARY KEY,
    category    TEXT NOT NULL,
    topic       TEXT NOT NULL DEFAULT '',
    status      TEXT NOT NULL DEFAULT 'open',
    answer      TEXT,
    created_at  DOUBLE PRECISION NOT NULL,
    updated_at  DOUBLE PRECISION NOT NULL
);

CREATE TABLE IF NOT EXISTS flood_members (
    cluster_id  BIGINT NOT NULL REFERENCES flood_clusters(id),
    message_id  BIGINT NOT NULL REFERENCES messages(id),
    replied_ts  TEXT,
    PRIMARY KEY (cluster_id, message_id)
);

-- Runtime switches (pause) and the embedder fingerprint.
CREATE TABLE IF NOT EXISTS kv (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
