CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_search;

-- What the store was built from, so that ingesting the same corpus again touches nothing.
CREATE TABLE corpus_state (
    only_row boolean PRIMARY KEY DEFAULT true CHECK (only_row),
    sha256 text NOT NULL
);

-- One row per distinct text: consecutive versions share most of their chunks. Rows depend on
-- their content alone, so they and their embeddings survive a re-ingest.
CREATE TABLE chunk (
    hash bytea PRIMARY KEY,
    -- pg_search cannot key an index on bytea.
    id bigint GENERATED ALWAYS AS IDENTITY UNIQUE,
    prefix text NOT NULL,
    body text NOT NULL,
    content text NOT NULL GENERATED ALWAYS AS (prefix || E'\n' || body) STORED
);

CREATE TABLE chunk_version (
    version_id text NOT NULL REFERENCES article_version (version_id),
    position int NOT NULL,
    hash bytea NOT NULL REFERENCES chunk,
    path text NOT NULL,
    PRIMARY KEY (version_id, position)
);

CREATE INDEX chunk_version_hash ON chunk_version (hash);

-- One partition per model, created by the code that embeds: a filtered exact scan reads one
-- model only. No approximate index; search is exact after the date filter.
CREATE TABLE chunk_embedding (
    model text NOT NULL,
    hash bytea NOT NULL REFERENCES chunk,
    embedding halfvec(1024) NOT NULL,
    PRIMARY KEY (model, hash)
) PARTITION BY LIST (model);

-- Two BM25 fields over the same text. The stemmer runs before accents are folded, so a query
-- typed without accents can miss ("fonciere" against "foncière"); the unstemmed folded field
-- catches it. Query both:
--   WHERE content ||| $q OR content::pdb.alias('content_folded') ||| $q
--   ORDER BY pdb.score(id) DESC
-- The simple tokenizer splits on apostrophes, so "l'impôt" is found by "impôt".
CREATE INDEX chunk_bm25 ON chunk USING paradedb (
    id,
    (content::pdb.simple('stopwords_language=french', 'stemmer=french', 'ascii_folding=true')),
    (content::pdb.simple('alias=content_folded', 'stopwords_language=french', 'ascii_folding=true'))
);
