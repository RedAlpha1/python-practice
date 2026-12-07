-- 004: approximate nearest-neighbour index for cosine search.
--
-- halfvec_cosine_ops matches search_pg's `ORDER BY embedding <=> q` (<=> is
-- cosine distance). A plain vector column could not be indexed at 3072 dims
-- (HNSW limit 2000); halfvec allows 4000, which is why 001 chose halfvec.
--
-- Defaults written out so they are visible: m = links per node,
-- ef_construction = candidate list size while building. Bigger = better
-- recall, slower build, bigger index.
CREATE INDEX faq_chunks_embedding_hnsw
    ON faq_chunks USING hnsw (embedding halfvec_cosine_ops)
    WITH (m = 16, ef_construction = 64);
