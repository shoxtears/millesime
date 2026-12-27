"""Connections to the SQLite files shared by threads and processes."""

import sqlite3
import time
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

_BUSY_SECONDS = 30


@contextmanager
def connect(path: Path) -> Generator[sqlite3.Connection]:
    """One autocommit connection per operation: they must not be shared between threads."""
    db = sqlite3.connect(path, timeout=_BUSY_SECONDS, isolation_level=None)
    try:
        yield db
    finally:
        db.close()


def create_database(path: Path, schema: str) -> None:
    """Create the file and its tables in WAL mode, even if several processes start at once."""
    path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + _BUSY_SECONDS
    with connect(path) as db:
        # SQLite does not wait on a lock while switching journal mode, so we retry ourselves.
        while True:
            try:
                db.execute("PRAGMA journal_mode=WAL")
                break
            except sqlite3.OperationalError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.01)
        db.executescript(schema)
