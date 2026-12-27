from pathlib import Path

import psycopg
import pytest

from millesime.config import Settings
from millesime.store.migrate import ChangedMigration, migrate

pytestmark = pytest.mark.db

SCHEMA = "migration_runner_test"


@pytest.fixture
def scratch():
    """A schema of its own, rolled back afterwards, so the runner starts from nothing."""
    with psycopg.connect(Settings.load().database_url) as connection:
        connection.execute(f"CREATE SCHEMA {SCHEMA}")
        connection.execute(f"SET LOCAL search_path TO {SCHEMA}")
        yield connection
        connection.rollback()


def test_applies_in_name_order_once(scratch, tmp_path: Path):
    (tmp_path / "0002_fill.sql").write_text("INSERT INTO item VALUES (1);")
    (tmp_path / "0001_create.sql").write_text("CREATE TABLE item (id int);")

    first = migrate(scratch, tmp_path)
    second = migrate(scratch, tmp_path)

    assert (first, second) == (["0001_create.sql", "0002_fill.sql"], [])
    assert scratch.execute("SELECT count(*) FROM item").fetchone() == (1,)


def test_a_changed_applied_file_raises(scratch, tmp_path: Path):
    file = tmp_path / "0001_create.sql"
    file.write_text("CREATE TABLE item (id int);")
    migrate(scratch, tmp_path)
    file.write_text("CREATE TABLE item (id bigint);")

    with pytest.raises(ChangedMigration, match=r"0001_create\.sql"):
        migrate(scratch, tmp_path)
