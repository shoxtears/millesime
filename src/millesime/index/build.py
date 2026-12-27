"""Chunk every version that applies and store the chunks: `python -m millesime.index.build`."""

from collections.abc import Sequence

import psycopg
from pydantic import JsonValue

from millesime.config import Settings
from millesime.index.chunker import Chunk, CountTokens, chunk_article
from millesime.index.report import update_report
from millesime.index.tables import chunk_hash, replace_chunks, winning_versions
from millesime.index.tokens import load_token_counter
from millesime.store.migrate import migrate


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
    settings = Settings.load()
    count_tokens = load_token_counter(settings.local_dir)
    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        migrate(conn)
        versions = winning_versions(conn)
        chunked: dict[str, Sequence[Chunk]] = {
            version.version_id: chunk_article(version, count_tokens) for version in versions
        }
        replace_chunks(conn, chunked)
    tables = sum("<table" in version.body_html.lower() for version in versions)
    statistics = chunk_statistics(chunked, tables, count_tokens)
    update_report("chunks", statistics)
    print(statistics)


if __name__ == "__main__":
    main()
