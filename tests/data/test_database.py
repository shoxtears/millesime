import psycopg
import pytest

from millesime.config import Settings


@pytest.mark.db
def test_database_offers_required_extensions():
    with psycopg.connect(Settings.load().database_url) as connection:
        rows = connection.execute("select name from pg_available_extensions").fetchall()

    assert {"vector", "pg_search", "btree_gist"} <= {name for (name,) in rows}
