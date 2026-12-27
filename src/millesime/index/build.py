"""Chunk every version that applies and store the chunks: `python -m millesime.index.build`."""

import argparse
import multiprocessing
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor

import psycopg
from psycopg.rows import TupleRow
from pydantic import JsonValue

from millesime.config import Settings
from millesime.index.chunker import Chunk, CountTokens, chunk_article
from millesime.index.report import update_report
from millesime.index.tables import StoredVersion, chunk_hash, replace_chunks, winning_versions
from millesime.index.tokens import load_token_counter
from millesime.store.migrate import migrate

# Set in each worker when it is forked.
_worker_counter: list[CountTokens] = []


def index_corpus(
    conn: psycopg.Connection[TupleRow], count_tokens: CountTokens, *, workers: int = 1
) -> tuple[list[StoredVersion], dict[str, Sequence[Chunk]]]:
    """Chunk the versions that apply and store the chunks. Any number of `workers` stores the
    same; more than one forks, so that they share the parent's token counter and its memory."""
    versions = winning_versions(conn)
    if workers == 1:
        chunks = [chunk_article(version, count_tokens) for version in versions]
    else:
        # Forked arguments are not pickled: the counter may be any function.
        with ProcessPoolExecutor(
            workers,
            mp_context=multiprocessing.get_context("fork"),
            initializer=_worker_counter.append,
            initargs=(count_tokens,),
        ) as pool:
            chunks = list(pool.map(_chunk_in_worker, versions, chunksize=64))
    chunked: dict[str, Sequence[Chunk]] = {
        version.version_id: found for version, found in zip(versions, chunks, strict=True)
    }
    replace_chunks(conn, chunked)
    return versions, chunked


def _chunk_in_worker(version: StoredVersion) -> list[Chunk]:
    return chunk_article(version, _worker_counter[0])


def chunk_statistics(
    chunked: dict[str, Sequence[Chunk]], tables: int, count_tokens: CountTokens
) -> dict[str, JsonValue]:
    distinct = {chunk_hash(chunk): chunk for chunks in chunked.values() for chunk in chunks}
    total = sum(map(len, chunked.values()))
    tokens = sorted(count_tokens(chunk.text) for chunk in distinct.values())
    return {
        "versions": len(chunked),
        "versions_without_chunks": sum(not chunks for chunks in chunked.values()),
        "versions_with_tables": tables,
        "chunks_before_deduplication": total,
        "chunks_after_deduplication": len(distinct),
        "deduplication_ratio": round(total / len(distinct), 3),
        "tokens": {
            **{f"p{p}": tokens[(len(tokens) - 1) * p // 100] for p in (50, 90, 99)},
            "max": tokens[-1],
        },
        "longest_chunk_characters": max(len(chunk.text) for chunk in distinct.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1, help="processes that chunk")
    arguments = parser.parse_args()
    settings = Settings.load()
    count_tokens = load_token_counter(settings.local_dir)
    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        migrate(conn)
        versions, chunked = index_corpus(conn, count_tokens, workers=arguments.workers)
    tables = sum("<table" in version.body_html.lower() for version in versions)
    statistics = chunk_statistics(chunked, tables, count_tokens)
    update_report("chunks", statistics)
    print(statistics)


if __name__ == "__main__":
    main()
