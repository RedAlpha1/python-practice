-- 001: pgvector extension and the FAQ chunk table.
-- Applied by scripts/migrate.py, which wraps each file in a transaction.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS faq_chunks (
    id         bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    faq_id     text        NOT NULL,          -- e.g. "f05" from data/faq.jsonl
    content    text        NOT NULL,          -- embedded text, BEFORE embed()'s prefix (see 003)
    category   text,                          -- optional, for filtering later
    -- Vectors from different models are not comparable (Phase 3), so every row
    -- says which model made it. Queries must filter on it.
    model      text        NOT NULL,
    dims       integer     NOT NULL CHECK (dims > 0),
    -- halfvec: 16-bit floats, half the size of vector. An HNSW index on plain
    -- vector allows at most 2000 dims; halfvec allows 4000, so 3072 fits.
    embedding  halfvec(3072) NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT dims_match_embedding CHECK (vector_dims(embedding) = dims)
);
