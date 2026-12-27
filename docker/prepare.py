"""Bring the demo database to the corpus before the API starts, and say how long each step took.

A second start finds the corpus in its volume and the chunks in the database, and does little.
"""

import time
from collections.abc import Callable

import psycopg

from millesime.config import Settings
from millesime.data import fetch
from millesime.index import build
from millesime.index.tokens import load_token_counter
from millesime.store import ingest


def timed(name: str, step: Callable[[], object]) -> None:
    started = time.monotonic()
    step()
    print(f"prepare: {name}: {time.monotonic() - started:.1f} s", flush=True)


def indexed(database_url: str) -> bool:
    with psycopg.connect(database_url) as connection:
        return connection.execute("SELECT EXISTS (SELECT FROM chunk_version)").fetchone() == (True,)


def main() -> None:
    settings = Settings.load()
    timed("download corpus", fetch.main)
    timed("ingest", ingest.main)
    if not indexed(settings.database_url):
        timed("download tokenizers", lambda: load_token_counter(settings.local_dir))
        # BM25 only: the database fills that index as the chunks are stored.
        timed("chunk and BM25 index", build.main)


if __name__ == "__main__":
    main()
