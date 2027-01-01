-- KB Gap Learner schema (mock setup: kb_entries in public, plugin tables in
-- kb_gap; real office collections are configured in schema.yaml).
--
-- Embedding dimension: defaults to 1536 (OpenAI text-embedding-3-small).
-- scripts/reset_db.py replaces vector(1536) with vector(<EMBEDDING_DIM>) from
-- .env when recreating the tables (for example 768 for Ollama nomic-embed-text).
-- Switching embedding models: change EMBEDDING_PROVIDER and EMBEDDING_DIM,
-- run scripts/reset_db.py, then re-embed (scripts/seed_and_search.py).
--
-- On the office database, never run the mock reset. Create only the kb_gap
-- tables with `uv run python -m server.setup_plugin_tables`.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE SCHEMA IF NOT EXISTS kb_gap;

CREATE TABLE IF NOT EXISTS kb_entries (
    id BIGSERIAL PRIMARY KEY,
    topic TEXT NOT NULL,
    content TEXT NOT NULL,
    source_urls TEXT[] NOT NULL DEFAULT '{}',
    evidence TEXT[] NOT NULL DEFAULT '{}',
    tax_year INTEGER,
    status TEXT NOT NULL DEFAULT 'pending'
        CHECK (status IN ('live', 'pending', 'rejected')),
    score REAL CHECK (score IS NULL OR (score >= 0 AND score <= 1)),
    added_by TEXT NOT NULL
        CHECK (added_by IN ('seed', 'auto', 'human')),
    notes TEXT,
    embedding vector(1536),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_kb_entries_status ON kb_entries (status);
CREATE INDEX IF NOT EXISTS idx_kb_entries_added_by ON kb_entries (added_by);

-- Cosine distance index for similarity searches using the <=> operator.
-- HNSW needs no training rows, so it works on a small seeded table too.
CREATE INDEX IF NOT EXISTS idx_kb_entries_embedding_cosine
    ON kb_entries USING hnsw (embedding vector_cosine_ops);

-- Plugin-owned tables: unapproved text never reaches the chatbot.
CREATE TABLE IF NOT EXISTS kb_gap.pending_entries (
    id BIGSERIAL PRIMARY KEY,
    collection TEXT NOT NULL,
    topic TEXT NOT NULL,
    content TEXT NOT NULL,
    source_urls TEXT[] NOT NULL DEFAULT '{}',
    evidence TEXT[] NOT NULL DEFAULT '{}',
    tax_year INTEGER,
    status TEXT NOT NULL DEFAULT 'pending'
        CHECK (status IN ('live', 'pending', 'rejected')),
    score REAL,
    added_by TEXT CHECK (added_by IN ('seed', 'auto', 'human')),
    notes TEXT,
    reason TEXT,
    embedding vector(1536),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_pending_entries_status ON kb_gap.pending_entries (status);

CREATE TABLE IF NOT EXISTS kb_gap.gap_questions (
    id BIGSERIAL PRIMARY KEY,
    question TEXT NOT NULL,
    clean_question TEXT,
    fallback_reply TEXT,
    status TEXT NOT NULL DEFAULT 'open'
        CHECK (status IN ('open', 'processed', 'skipped', 'deferred_deadline')),
    reason TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_gap_questions_status ON kb_gap.gap_questions (status);

CREATE TABLE IF NOT EXISTS kb_gap.source_pages (
    url TEXT PRIMARY KEY,
    text TEXT NOT NULL,
    fetched_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS kb_gap.run_log (
    id BIGSERIAL PRIMARY KEY,
    run_id TEXT NOT NULL,
    gap_id BIGINT,
    step TEXT NOT NULL,
    result TEXT NOT NULL,
    detail TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_run_log_run_id ON kb_gap.run_log (run_id);
