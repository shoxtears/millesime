import os

import psycopg
import pytest
from api_fakes import VERSIONS
from psycopg import sql
from psycopg.conninfo import make_conninfo

from millesime.index.chunker import chunk_article
from millesime.index.tables import replace_chunks, winning_versions
from millesime.store.ingest import ingest
from millesime.store.migrate import migrate


@pytest.fixture(scope="session")
def small_corpus(test_database):
    """The URL of a schema of its own holding the small corpus; committed, so that the
    server's connections see it, and dropped afterwards."""
    schema = f"api_test_{os.getpid()}"
    url = make_conninfo(test_database, options=f"-csearch_path={schema},public")
    drop = sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema))
    with psycopg.connect(test_database, autocommit=True) as server:
        server.execute(drop)
        server.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    with psycopg.connect(url, autocommit=True) as connection:
        migrate(connection)
        ingest(connection, VERSIONS)
        replace_chunks(
            connection,
            {
                stored.version_id: chunk_article(stored, lambda text: len(text.split()))
                for stored in winning_versions(connection)
            },
        )
    yield url
    with psycopg.connect(test_database, autocommit=True) as server:
        server.execute(drop)


@pytest.fixture
def connection(small_corpus):
    with psycopg.connect(small_corpus, autocommit=True) as found:
        yield found
