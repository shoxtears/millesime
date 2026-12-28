import hashlib
from datetime import date
from decimal import Decimal

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo

from millesime.data.corpus import RawVersion
from millesime.index.build import index_corpus
from millesime.store.ingest import ingest
from millesime.store.migrate import migrate

pytestmark = pytest.mark.db


def raw(number: int, year: int) -> RawVersion:
    # A shared paragraph, so that deduplication has something to do, and one of its own.
    markup = "<p>I. " + "partagé " * 300 + "</p><p>II. " + f"mot{number}x{year} " * 300 + "</p>"
    return RawVersion(
        version_id=f"V{number}-{year}",
        cid=f"CID-{number}",
        num=str(number),
        status="VIGUEUR",
        html=markup,
        text="",
        nota="",
        start=date(year, 1, 1),
        end=date(year + 1, 1, 1),
        version_no=Decimal(year),
        code_id="LEGITEXT000006069577",
        section_path="Titre > Chapitre",
    )


VERSIONS = [raw(number, year) for number in range(40) for year in (2000, 2001)]


def built(database: str, workers: int) -> tuple[list[tuple[object, ...]], ...]:
    """The stored chunks and mappings after one build in a schema of its own."""
    schema = sql.Identifier(f"build_test_{workers}")
    drop = sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(schema)
    url = make_conninfo(database, options=f"-csearch_path=build_test_{workers},public")
    with psycopg.connect(database, autocommit=True) as server:
        server.execute(drop)
        server.execute(sql.SQL("CREATE SCHEMA {}").format(schema))
    try:
        with psycopg.connect(url, autocommit=True) as connection:
            migrate(connection)
            ingest(connection, VERSIONS)
            index_corpus(connection, lambda text: len(text.split()), workers=workers)
            return (
                connection.execute("SELECT hash, prefix, body FROM chunk ORDER BY hash").fetchall(),
                connection.execute(
                    "SELECT version_id, position, hash, path FROM chunk_version "
                    "ORDER BY version_id, position"
                ).fetchall(),
            )
    finally:
        with psycopg.connect(database, autocommit=True) as server:
            server.execute(drop)


def digest(rows: list[tuple[object, ...]]) -> str:
    return hashlib.sha256(repr(rows).encode()).hexdigest()


def test_any_number_of_workers_stores_the_same_index(test_database):
    chunks, mappings = built(test_database, 1)
    parallel_chunks, parallel_mappings = built(test_database, 3)

    assert len(mappings) > len(chunks) > len(VERSIONS) / 2
    assert parallel_chunks == chunks
    assert parallel_mappings == mappings
    assert digest(parallel_mappings) == digest(mappings)
