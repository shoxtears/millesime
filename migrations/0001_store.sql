CREATE EXTENSION IF NOT EXISTS btree_gist;

-- One spelling for a printed article number: "L. 16 B" and "L16 B" are the same article.
CREATE FUNCTION normalise_num(num text) RETURNS text
    LANGUAGE sql IMMUTABLE STRICT PARALLEL SAFE
    RETURN upper(regexp_replace(num, '[\s.\u00a0\u2009\u202f]', '', 'g'));

-- Every upstream row, quarantined ones included, so that nothing is dropped silently.
CREATE TABLE article_version (
    cid text NOT NULL,
    version_id text NOT NULL,
    code_id text NOT NULL,
    num text NOT NULL,
    version_no numeric NOT NULL,
    status text NOT NULL,
    section_path text NOT NULL,
    body_html text NOT NULL,
    body_text text NOT NULL,
    nota text NOT NULL,
    raw_start date NOT NULL,
    raw_end date NOT NULL,
    PRIMARY KEY (cid, version_id),
    UNIQUE (version_id)
);

CREATE INDEX article_version_num ON article_version (normalise_num(num));

-- Which version of an article applies on which days, as half-open ranges.
CREATE TABLE version_interval (
    cid text NOT NULL,
    valid daterange NOT NULL CHECK (NOT isempty(valid)),
    version_id text NOT NULL,
    PRIMARY KEY (cid, valid WITHOUT OVERLAPS),
    FOREIGN KEY (cid, version_id) REFERENCES article_version (cid, version_id)
);

CREATE INDEX version_interval_version ON version_interval (version_id);

-- No separate index on valid: the primary key's GiST index also answers `valid @> date`
-- across all articles (checked with EXPLAIN).

CREATE TABLE quarantine (
    version_id text PRIMARY KEY,
    reason text NOT NULL
);
