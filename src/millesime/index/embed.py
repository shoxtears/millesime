"""Embed the chunks that have no vector yet: `python -m millesime.index.embed [model ...]`.

Interrupting is safe: vectors are committed a few hundred at a time and never recomputed.
"""

import argparse
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
import psycopg
from psycopg import sql
from psycopg.rows import TupleRow
from pydantic import JsonValue

from millesime.config import Settings
from millesime.index.report import update_report
from millesime.index.spec import SPECS, EmbedderSpec
from millesime.store.migrate import migrate

_COMMIT_EVERY = 256


class Embedder(Protocol):
    key: str
    """Stored with each vector: `EmbedderSpec.key`. Queries filter on it."""

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray: ...

    def encode_query(self, text: str) -> np.ndarray: ...


def load_embedder(name: str) -> Embedder:
    """A model of `SPECS`, or a directory holding one (the fine-tuned model)."""
    # Imported here: torch takes seconds, and most of the project never embeds.
    from millesime.index.model import SentenceTransformerEmbedder

    spec = SPECS.get(name)
    if spec is None:
        if not Path(name).is_dir():
            raise ValueError(f"unknown model {name!r}; known: {', '.join(SPECS)}")
        spec = EmbedderSpec(name=name, revision=None)
    return SentenceTransformerEmbedder(spec, Settings.load().local_dir)


def embed_missing(
    conn: psycopg.Connection[TupleRow], embedder: Embedder, *, commit_every: int = _COMMIT_EVERY
) -> int:
    """Store a vector for every chunk that has none for this model; return how many."""
    _create_partition(conn, embedder.key)
    missing = _missing(conn, embedder.key)
    started = time.monotonic()
    for start in range(0, len(missing), commit_every):
        batch = missing[start : start + commit_every]
        vectors = embedder.encode_documents([content for _, content in batch])
        with conn.transaction(), conn.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO chunk_embedding (model, hash, embedding) VALUES (%s, %s, %s::halfvec)",
                [
                    (embedder.key, digest, str(vector.tolist()))
                    for (digest, _), vector in zip(batch, vectors, strict=True)
                ],
            )
        done = start + len(batch)
        rate = done / (time.monotonic() - started)
        print(f"{embedder.key}: {done}/{len(missing)}, {rate:.1f} chunks/s", flush=True)
    return len(missing)


def _missing(conn: psycopg.Connection[TupleRow], key: str) -> list[tuple[bytes, str]]:
    """Longest first, so that texts of one batch have about the same length."""
    return conn.execute(
        "SELECT c.hash, c.content FROM chunk c WHERE NOT EXISTS "
        "(SELECT 1 FROM chunk_embedding e WHERE e.model = %s AND e.hash = c.hash) "
        "ORDER BY length(c.content) DESC, c.hash",
        [key],
    ).fetchall()


def _create_partition(conn: psycopg.Connection[TupleRow], key: str) -> None:
    slug = "".join(c if c.isalnum() else "_" for c in key.lower())[-40:]
    conn.execute(
        sql.SQL(
            "CREATE TABLE IF NOT EXISTS {} PARTITION OF chunk_embedding FOR VALUES IN ({})"
        ).format(sql.Identifier(f"chunk_embedding_{slug}"), sql.Literal(key))
    )


def _table_sizes(conn: psycopg.Connection[TupleRow]) -> dict[str, JsonValue]:
    """Bytes on disk, indexes and TOAST included; partitions are listed one by one."""
    rows = conn.execute(
        "SELECT c.relname, pg_total_relation_size(c.oid) FROM pg_class c "
        "WHERE c.relnamespace = current_schema()::regnamespace "
        "AND (c.relkind = 'r' AND (c.relname LIKE 'chunk%%' OR c.relname = 'article_version') "
        "OR c.relname = 'chunk_bm25') ORDER BY c.relname"
    ).fetchall()
    return {name: size for name, size in rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*", default=list(SPECS))
    arguments = parser.parse_args()
    settings = Settings.load()
    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        migrate(conn)
        for name in arguments.models:
            embedder = load_embedder(name)
            started = time.monotonic()
            count = embed_missing(conn, embedder)
            seconds = time.monotonic() - started
            # A run with nothing left to do must not overwrite the figures of the real one.
            if count:
                update_report(
                    f"embedding {name}",
                    {
                        "chunks": count,
                        "seconds": round(seconds, 1),
                        "chunks_per_second": round(count / seconds, 1),
                    },
                )
        conn.execute("VACUUM ANALYZE chunk, chunk_version, chunk_embedding")
        update_report("table_bytes", _table_sizes(conn))


if __name__ == "__main__":
    main()
