"""Bring the demo database to the corpus before the API starts, and say how long each step took.

A second start finds the corpus in its volume and the chunks in the database, and does little.
"""

import multiprocessing
import os
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor

import psycopg

from millesime.config import Settings
from millesime.data import fetch
from millesime.index.chunker import Chunk, CountTokens, chunk_article
from millesime.index.tables import StoredVersion, replace_chunks, winning_versions
from millesime.index.tokens import load_token_counter
from millesime.store import ingest

_MAX_WORKERS = 6
# Loaded once, before the workers are forked, so that they share its memory.
_counters: list[CountTokens] = []


def timed(name: str, step: Callable[[], object]) -> None:
    started = time.monotonic()
    step()
    print(f"prepare: {name}: {time.monotonic() - started:.1f} s", flush=True)


def indexed(database_url: str) -> bool:
    with psycopg.connect(database_url) as connection:
        return connection.execute("SELECT EXISTS (SELECT FROM chunk_version)").fetchone() == (True,)


def chunked(version: StoredVersion) -> tuple[str, list[Chunk]]:
    return version.version_id, chunk_article(version, _counters[0])


def index(database_url: str) -> None:
    """What `millesime.index.build` stores, chunked on several processors: on one it takes ten
    minutes. BM25 only; the database fills that index as the chunks are stored."""
    workers = min(os.cpu_count() or 1, _MAX_WORKERS)
    fork = multiprocessing.get_context("fork")
    with psycopg.connect(database_url, autocommit=True) as connection:
        versions = winning_versions(connection)
        with ProcessPoolExecutor(workers, mp_context=fork) as pool:
            found = dict(pool.map(chunked, versions, chunksize=64))
        replace_chunks(connection, found)


def main() -> None:
    settings = Settings.load()
    timed("download corpus", fetch.main)
    timed("ingest", ingest.main)
    if not indexed(settings.database_url):
        timed(
            "download tokenizers",
            lambda: _counters.append(load_token_counter(settings.local_dir)),
        )
        timed("chunk and BM25 index", lambda: index(settings.database_url))


if __name__ == "__main__":
    main()
