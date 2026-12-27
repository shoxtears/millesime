"""The queries over chunks in force on a date. Every filter applies before any cut.

Both searches are exact: every candidate is scored, so there is no approximate index to tune.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import LiteralString

import numpy as np
import psycopg
from psycopg.rows import TupleRow, class_row

Connection = psycopg.Connection[TupleRow]

# The chunks in force are collected first. Left to its estimates the planner computes the
# distance to every chunk and filters afterwards, which is slower on the real vectors
# (`millesime.retrieval.approximate` measures both).
_DENSE_CHUNKS: LiteralString = """
WITH candidates AS MATERIALIZED (
    SELECT DISTINCT cv.hash FROM version_interval i JOIN chunk_version cv USING (version_id)
    WHERE i.valid @> %(on)s::date)
SELECT e.hash, 1 - (e.embedding <=> %(vector)s::halfvec) AS score
FROM candidates JOIN chunk_embedding e ON e.model = %(model)s AND e.hash = candidates.hash
ORDER BY score DESC, e.hash LIMIT %(limit)s
"""

_DENSE_ARTICLES: LiteralString = """
SELECT hash, score FROM (
    SELECT DISTINCT ON (i.cid) e.hash, 1 - (e.embedding <=> %(vector)s::halfvec) AS score
    FROM version_interval i
    JOIN chunk_version cv ON cv.version_id = i.version_id
    JOIN chunk_embedding e ON e.model = %(model)s AND e.hash = cv.hash
    WHERE i.valid @> %(on)s::date
    ORDER BY i.cid, score DESC, e.hash
) AS best ORDER BY score DESC, hash LIMIT %(limit)s
"""

# Both BM25 fields: see migrations/0002_index.sql. The date filter sits in the query that
# scores, before its ORDER BY and LIMIT. Written this way pg_search scores in parallel;
# collecting the matches in a materialised CTE first gave the same rows about ten times slower.
_BM25_CHUNKS: LiteralString = """
SELECT c.hash, pdb.score(c.id) AS score FROM chunk c
WHERE (c.content ||| %(query)s OR c.content::pdb.alias('content_folded') ||| %(query)s)
AND EXISTS (
    SELECT 1 FROM chunk_version cv JOIN version_interval i USING (version_id)
    WHERE cv.hash = c.hash AND i.valid @> %(on)s::date)
ORDER BY score DESC, c.hash LIMIT %(limit)s
"""

_BM25_ARTICLES: LiteralString = """
SELECT hash, score FROM (
    SELECT DISTINCT ON (i.cid) c.hash, pdb.score(c.id) AS score
    FROM chunk c
    JOIN chunk_version cv ON cv.hash = c.hash
    JOIN version_interval i ON i.version_id = cv.version_id AND i.valid @> %(on)s::date
    WHERE c.content ||| %(query)s OR c.content::pdb.alias('content_folded') ||| %(query)s
    ORDER BY i.cid, score DESC, c.hash
) AS best ORDER BY score DESC, hash LIMIT %(limit)s
"""


@dataclass(frozen=True, slots=True)
class Passage:
    """A chunk as part of the version of one article that applies on the date."""

    hash: bytes
    cid: str
    version_id: str
    num: str
    code_id: str
    prefix: str
    body: str
    content: str
    valid_from: date
    valid_to: date | None


class MissingVectors(ValueError):
    """An arm would search fewer chunks than the others, and its recall would say so."""


def require_vectors(conn: Connection, key: str, model: str) -> None:
    """Every chunk in use must have a vector under `key`; `model` is what `index.embed` takes."""
    row = conn.execute(
        "SELECT count(DISTINCT cv.hash), count(DISTINCT e.hash) FROM chunk_version cv "
        "LEFT JOIN chunk_embedding e ON e.model = %s AND e.hash = cv.hash",
        [key],
    ).fetchone()
    needed, present = (0, 0) if row is None else (int(row[0]), int(row[1]))
    if needed == 0 or present < needed:
        raise MissingVectors(
            f"vectors of {key}: {present} of {needed} chunks have one. Fill the gap with "
            f"`uv run python -m millesime.index.embed {model}`"
        )


def vector_digest(conn: Connection, key: str) -> str:
    """Over every vector stored under `key` with the chunk it belongs to; seconds on the corpus."""
    row = conn.execute(
        "SELECT md5(string_agg(encode(hash, 'hex') || md5(halfvec_send(embedding)), ',' "
        "ORDER BY hash)) FROM chunk_embedding WHERE model = %s",
        [key],
    ).fetchone()
    return str(row[0] if row else None)


def dense_chunks(
    conn: Connection, model: str, vector: np.ndarray, on: date, limit: int
) -> list[tuple[bytes, float]]:
    """The nearest chunks, with their cosine similarity."""
    parameters = {"model": model, "vector": _literal(vector), "on": on, "limit": limit}
    return conn.execute(_DENSE_CHUNKS, parameters).fetchall()


def dense_articles(
    conn: Connection, model: str, vector: np.ndarray, on: date, limit: int
) -> list[tuple[bytes, float]]:
    """The nearest chunk of each of the `limit` nearest articles."""
    parameters = {"model": model, "vector": _literal(vector), "on": on, "limit": limit}
    return conn.execute(_DENSE_ARTICLES, parameters).fetchall()


def bm25_chunks(conn: Connection, query: str, on: date, limit: int) -> list[tuple[bytes, float]]:
    return conn.execute(_BM25_CHUNKS, {"query": query, "on": on, "limit": limit}).fetchall()


def bm25_articles(conn: Connection, query: str, on: date, limit: int) -> list[tuple[bytes, float]]:
    return conn.execute(_BM25_ARTICLES, {"query": query, "on": on, "limit": limit}).fetchall()


def passages(conn: Connection, hashes: Sequence[bytes], on: date) -> list[Passage]:
    with conn.cursor(row_factory=class_row(Passage)) as cursor:
        return cursor.execute(
            "SELECT DISTINCT c.hash, i.cid, i.version_id, v.num, v.code_id, c.prefix, "
            "c.body, c.content, "
            "lower(i.valid) AS valid_from, upper(i.valid) AS valid_to "
            "FROM chunk c JOIN chunk_version cv ON cv.hash = c.hash "
            "JOIN version_interval i ON i.version_id = cv.version_id AND i.valid @> %s::date "
            "JOIN article_version v ON v.version_id = i.version_id "
            "WHERE c.hash = ANY(%s)",
            [on, list(hashes)],
        ).fetchall()


def _literal(vector: np.ndarray) -> str:
    return str(vector.tolist())
