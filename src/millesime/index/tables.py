"""Write the chunks of the versions that apply, keeping what is already stored."""

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import psycopg
from psycopg.rows import TupleRow, class_row

from millesime.index.chunker import Chunk


@dataclass(frozen=True, slots=True)
class StoredVersion:
    version_id: str
    code_id: str
    num: str
    section_path: str
    body_html: str
    body_text: str


def winning_versions(conn: psycopg.Connection[TupleRow]) -> list[StoredVersion]:
    """The versions that apply on at least one day; the others are never retrieved."""
    with conn.cursor(row_factory=class_row(StoredVersion)) as cursor:
        return cursor.execute(
            "SELECT version_id, code_id, num, section_path, body_html, body_text "
            "FROM article_version v WHERE EXISTS "
            "(SELECT 1 FROM version_interval i WHERE i.version_id = v.version_id) "
            "ORDER BY version_id"
        ).fetchall()


def chunk_hash(chunk: Chunk) -> bytes:
    return hashlib.sha256(f"{chunk.prefix}\0{chunk.body}".encode()).digest()


def replace_chunks(
    conn: psycopg.Connection[TupleRow], chunked: Mapping[str, Sequence[Chunk]]
) -> None:
    """Make the mapping match `chunked`; texts already stored keep their row and their vectors."""
    distinct = {chunk_hash(chunk): chunk for chunks in chunked.values() for chunk in chunks}
    with conn.transaction(), conn.cursor() as cursor:
        cursor.execute(
            "CREATE TEMPORARY TABLE incoming (hash bytea, prefix text, body text) ON COMMIT DROP"
        )
        with cursor.copy("COPY incoming (hash, prefix, body) FROM STDIN") as copy:
            for digest, chunk in distinct.items():
                copy.write_row((digest, chunk.prefix, chunk.body))
        cursor.execute(
            "INSERT INTO chunk (hash, prefix, body) SELECT hash, prefix, body FROM incoming "
            "ON CONFLICT (hash) DO NOTHING"
        )
        cursor.execute("DELETE FROM chunk_version")
        with cursor.copy(
            "COPY chunk_version (version_id, position, hash, path) FROM STDIN"
        ) as copy:
            for version_id, chunks in chunked.items():
                for chunk in chunks:
                    copy.write_row((version_id, chunk.position, chunk_hash(chunk), chunk.path))
        for table in ("chunk_embedding", "chunk"):
            cursor.execute(
                f"DELETE FROM {table} t WHERE NOT EXISTS "
                "(SELECT 1 FROM chunk_version v WHERE v.hash = t.hash)"
            )
        # A second call in the same transaction creates it again.
        cursor.execute("DROP TABLE incoming")
        cursor.execute("ANALYZE chunk, chunk_version")
