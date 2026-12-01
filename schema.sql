-- Database schema (PostgreSQL). Also created automatically by SQLAlchemy.
CREATE TABLE IF NOT EXISTS meetings (
    id          SERIAL PRIMARY KEY,
    title       TEXT NOT NULL,
    filename    TEXT,
    status      TEXT NOT NULL DEFAULT 'queued',  -- queued | transcribing | summarizing | done | failed
    error       TEXT,
    attempts    INTEGER NOT NULL DEFAULT 0,
    transcript  TEXT,
    summary     TEXT,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS decisions (
    id          SERIAL PRIMARY KEY,
    meeting_id  INTEGER NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
    text        TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS action_items (
    id          SERIAL PRIMARY KEY,
    meeting_id  INTEGER NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
    task        TEXT NOT NULL,
    owner       TEXT,
    due         TEXT
);
CREATE INDEX IF NOT EXISTS idx_actions_meeting ON action_items(meeting_id);
CREATE INDEX IF NOT EXISTS idx_actions_owner ON action_items(owner);
CREATE INDEX IF NOT EXISTS idx_meetings_search ON meetings USING gin (to_tsvector('english', coalesce(summary,'') || ' ' || coalesce(transcript,'')));
