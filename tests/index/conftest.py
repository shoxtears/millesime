import psycopg
import pytest

from millesime.config import Settings
from millesime.store.migrate import migrate

SCHEMA = "index_test"


@pytest.fixture
def scratch():
    """An empty store in a schema of its own, rolled back afterwards."""
    with psycopg.connect(Settings.load().database_url) as connection:
        connection.execute(f"CREATE SCHEMA {SCHEMA}")
        connection.execute(f"SET LOCAL search_path TO {SCHEMA}, public")
        migrate(connection)
        yield connection
        connection.rollback()
