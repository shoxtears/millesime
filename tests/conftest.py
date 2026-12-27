"""Skip corpus and database tests when their input is absent, or fail when CI requires them."""

import os
from dataclasses import dataclass
from functools import cache

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict
from psycopg.rows import TupleRow

from millesime.config import Settings
from millesime.data.corpus import load_versions
from millesime.store.ingest import IngestReport, ingest
from millesime.store.migrate import migrate


def _corpus_problem() -> str | None:
    parquet = Settings.load().data_dir / "data" / "articles_cgi_versioned.parquet"
    return None if parquet.is_file() else f"corpus absent: {parquet} (run `make data`)"


@cache
def _database_problem() -> str | None:
    try:
        psycopg.connect(Settings.load().database_url, connect_timeout=2).close()
    except psycopg.OperationalError:
        return "Postgres is not reachable (run `make up`)"
    return None


def pytest_runtest_setup(item: pytest.Item) -> None:
    checks = {"corpus": _corpus_problem, "db": _database_problem}
    for marker, check in checks.items():
        if item.get_closest_marker(marker) is None:
            continue
        problem = check()
        if problem is None:
            continue
        if os.environ.get("MILLESIME_REQUIRE_ALL") == "1":
            pytest.fail(problem, pytrace=False)
        pytest.skip(problem)


@dataclass(frozen=True)
class IngestedStore:
    connection: psycopg.Connection[TupleRow]
    report: IngestReport


@pytest.fixture(scope="session")
def test_database() -> str:
    """The URL of the test database, created on first use. Tests write nowhere else."""
    settings = Settings.load()
    name = conninfo_to_dict(settings.test_database_url)["dbname"]
    with psycopg.connect(settings.database_url, autocommit=True) as server:
        if (
            server.execute("SELECT 1 FROM pg_database WHERE datname = %s", [name]).fetchone()
            is None
        ):
            server.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(str(name))))
    return settings.test_database_url


@pytest.fixture(scope="session")
def ingested(test_database):
    """The whole corpus, ingested once into the test database."""
    with psycopg.connect(test_database, autocommit=True) as connection:
        migrate(connection)
        versions = load_versions(Settings.load().data_dir)
        yield IngestedStore(connection, ingest(connection, versions))
