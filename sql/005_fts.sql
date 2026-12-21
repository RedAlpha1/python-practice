-- 005: full-text search over faq_chunks.content, for keyword_search_pg().
--
-- GENERATED ... STORED: Postgres computes content_tsv on every insert and
-- update, so the loader does not change and the column cannot go stale.
-- 'simple' config: lowercase and split only, no stemming, no stopwords. It
-- treats Hinglish and Devanagari the same as English; 'english' would stem
-- Hinglish words into nonsense ("paise" -> "pais"). keyword_search_pg can try
-- 'english' too, computed per query instead of from this column.
--
-- The config must be written as a literal: to_tsvector(regconfig, text) is
-- immutable, which a generated column requires.
ALTER TABLE faq_chunks
    ADD COLUMN content_tsv tsvector
    GENERATED ALWAYS AS (to_tsvector('simple', content)) STORED;

-- GIN: an inverted index, word -> rows containing it. Serves `content_tsv @@ q`.
CREATE INDEX faq_chunks_content_tsv_gin ON faq_chunks USING gin (content_tsv);
