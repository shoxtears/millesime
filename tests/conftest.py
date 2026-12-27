"""Skip corpus and database tests when their input is absent, or fail when CI requires them."""

import os
from functools import cache

import psycopg
import pytest

from millesime.config import Settings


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
