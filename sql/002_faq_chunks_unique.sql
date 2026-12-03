-- 002: one row per (FAQ, model), so the loader can upsert with ON CONFLICT.
-- A new embedding model gets its own rows; reloading the same model updates them.

CREATE UNIQUE INDEX IF NOT EXISTS faq_chunks_faq_id_model_key
    ON faq_chunks (faq_id, model);
