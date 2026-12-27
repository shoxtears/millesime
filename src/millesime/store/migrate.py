"""Apply the SQL files of `migrations/` once each, in name order."""

import hashlib
from pathlib import Path

import psycopg
from psycopg.rows import TupleRow

MIGRATIONS_DIR = Path(__file__).parents[3] / "migrations"

# Any constant works; it only has to be the same for every process that migrates.
_LOCK_KEY = 0x6D696C6C


class ChangedMigration(Exception):
    """An applied file was edited: the database no longer matches what the repo describes."""

    def __init__(self, name: str) -> None:
        super().__init__(f"{name} changed after it was applied; add a new migration instead")
        self.name = name


def migrate(conn: psycopg.Connection[TupleRow], directory: Path = MIGRATIONS_DIR) -> list[str]:
    """Return the names of the files applied by this call."""
    files = sorted(directory.glob("*.sql"))
    if not files:
        raise FileNotFoundError(f"no migrations in {directory}")
    applied_now: list[str] = []
    with conn.transaction():
        conn.execute("SELECT pg_advisory_xact_lock(%s)", [_LOCK_KEY])
        conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_migration ("
            "name text PRIMARY KEY, sha256 text NOT NULL, "
            "applied_at timestamptz NOT NULL DEFAULT now())"
        )
        applied: dict[str, str] = dict(
            conn.execute("SELECT name, sha256 FROM schema_migration").fetchall()
        )
        for file in files:
            content = file.read_bytes()
            digest = hashlib.sha256(content).hexdigest()
            if file.name in applied:
                if applied[file.name] != digest:
                    raise ChangedMigration(file.name)
                continue
            conn.execute(content)
            conn.execute(
                "INSERT INTO schema_migration (name, sha256) VALUES (%s, %s)", [file.name, digest]
            )
            applied_now.append(file.name)
    return applied_now
