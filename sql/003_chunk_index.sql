-- 003: allow several chunks per FAQ (Phase 5 splits long documents).
-- Not repeat-safe on purpose: schema_migrations makes sure it runs once.

-- Existing rows are each a whole FAQ, i.e. chunk 0. The DEFAULT fills them in,
-- then is dropped so new rows must say which chunk they are.
ALTER TABLE faq_chunks
    ADD COLUMN chunk_index integer NOT NULL DEFAULT 0
    CONSTRAINT chunk_index_non_negative CHECK (chunk_index >= 0);
ALTER TABLE faq_chunks ALTER COLUMN chunk_index DROP DEFAULT;

-- One row per (FAQ, model, chunk) instead of per (FAQ, model).
DROP INDEX faq_chunks_faq_id_model_key;
CREATE UNIQUE INDEX faq_chunks_faq_id_model_chunk_key
    ON faq_chunks (faq_id, model, chunk_index);

-- Shown by \d+ and in DBeaver, so the warning travels with the table.
COMMENT ON COLUMN faq_chunks.content IS
    'Text passed to embed(), WITHOUT the prefix embed() adds '
    '("title: none | text: " for documents). Re-embed with '
    'embed([content], kind="document"), not by sending content to the API raw.';
