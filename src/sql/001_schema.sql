-- Chunk metadata and embeddings for the PostgreSQL docs RAG chatbot.
-- Safe to rerun. It does not alter a table that already exists.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
    content_hash  text PRIMARY KEY CHECK (content_hash ~ '^[0-9a-f]{64}$'),
    -- Deferred so a reload can shift chunk ids between rows within one transaction.
    chunk_id      text NOT NULL UNIQUE DEFERRABLE INITIALLY DEFERRED,
    chunk_index   integer NOT NULL
        GENERATED ALWAYS AS (substring(chunk_id FROM '[0-9]+$')::integer) STORED,
    unit_id       text NOT NULL,
    parent_id     text,
    anchor_id     text NOT NULL,
    url           text NOT NULL,
    doc_type      text NOT NULL,
    breadcrumb    text NOT NULL,
    command_names text[] NOT NULL DEFAULT '{}',
    guc_name      text,
    text          text NOT NULL,
    embed_text    text NOT NULL,
    token_count   integer NOT NULL CHECK (token_count > 0),
    oversized     boolean NOT NULL,
    embedding     vector(1024) NOT NULL
);

-- Neighbor and parent expansion.
CREATE INDEX IF NOT EXISTS chunks_unit_idx ON chunks (unit_id, chunk_index);

-- Exact-match boosting.
CREATE INDEX IF NOT EXISTS chunks_guc_idx ON chunks (guc_name) WHERE guc_name IS NOT NULL;
CREATE INDEX IF NOT EXISTS chunks_commands_idx ON chunks USING gin (command_names);