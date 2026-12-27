"""Exact search against HNSW: `python -m millesime.retrieval.approximate`.

For the decision record. It copies one model's vectors into a table of its own, indexes the
copy, compares, and drops it; `chunk_embedding` is only read. The queries are the FiscalQA
prompts on their dates, with the date filter of the `dense` arm.
"""

import argparse
import time
from collections.abc import Sequence
from datetime import date
from typing import LiteralString

import numpy as np
import psycopg
from psycopg import sql
from pydantic import JsonValue

from millesime.config import Settings
from millesime.index.embed import load_embedder
from millesime.index.report import update_report
from millesime.index.spec import BGE_M3
from millesime.retrieval.candidates import Connection, dense_chunks
from millesime.retrieval.evaluate import REPORT_PATH, fiscalqa_queries, percentiles

_COPY = "retrieval_hnsw_copy"
_LIMIT = 50
_EF_SEARCH = (40, 100, 200)
_ITERATIVE = ("off", "relaxed_order")

# No tie-break in ORDER BY: the index is only used when the distance alone orders the rows.
_APPROXIMATE: LiteralString = """
SELECT e.hash FROM retrieval_hnsw_copy e WHERE EXISTS (
    SELECT 1 FROM chunk_version cv JOIN version_interval i USING (version_id)
    WHERE cv.hash = e.hash AND i.valid @> %(on)s::date)
ORDER BY e.embedding <=> %(vector)s::halfvec LIMIT 50
"""

# The other exact form, the one the planner orders itself: see `candidates._DENSE_CHUNKS`.
_FILTER_AS_PLANNED: LiteralString = """
SELECT e.hash, 1 - (e.embedding <=> %(vector)s::halfvec) AS score FROM chunk_embedding e
WHERE e.model = %(model)s AND EXISTS (
    SELECT 1 FROM chunk_version cv JOIN version_interval i USING (version_id)
    WHERE cv.hash = e.hash AND i.valid @> %(on)s::date)
ORDER BY score DESC, e.hash LIMIT 50
"""


def compare(conn: Connection, model: str, queries: Sequence[tuple[np.ndarray, date]]) -> JsonValue:
    """Recall@50 against exact search, and latency, over pairs of a query vector and a date."""
    exact: list[list[bytes]] = []
    timings: dict[str, list[float]] = {"exact": [], "exact_filter_as_planned": []}
    vectors = [(vector, str(vector.tolist()), on) for vector, on in queries]
    literals = [(literal, on) for _, literal, on in vectors]
    # Once before timing, so that both forms read from a warm cache.
    for vector, literal, on in vectors[:5]:
        dense_chunks(conn, model, vector, on, _LIMIT)
        conn.execute(_FILTER_AS_PLANNED, {"vector": literal, "on": on, "model": model})
    for vector, literal, on in vectors:
        started = time.perf_counter()
        rows = dense_chunks(conn, model, vector, on, _LIMIT)
        timings["exact"].append(time.perf_counter() - started)
        exact.append([digest for digest, _ in rows])
        started = time.perf_counter()
        other = conn.execute(
            _FILTER_AS_PLANNED, {"vector": literal, "on": on, "model": model}
        ).fetchall()
        timings["exact_filter_as_planned"].append(time.perf_counter() - started)
        if [digest for digest, _ in other] != exact[-1]:
            raise RuntimeError("the two exact forms disagree")
    result: dict[str, JsonValue] = {
        "model": model,
        "queries": len(queries),
        "exact_latency_s": {**percentiles(timings["exact"])},
        "exact_filter_as_planned_latency_s": {**percentiles(timings["exact_filter_as_planned"])},
    }
    _build_copy(conn, model, result)
    try:
        # The copy is small enough that the planner would rather scan it, which is exact search
        # again. These two settings make it walk the index, the thing being measured.
        conn.execute("SET enable_seqscan = off")
        conn.execute("SET enable_sort = off")
        runs: list[JsonValue] = []
        for iterative in _ITERATIVE:
            for ef_search in _EF_SEARCH:
                runs.append(_approximate(conn, literals, exact, ef_search, iterative))
        result["hnsw"] = runs
    finally:
        conn.execute("RESET enable_seqscan")
        conn.execute("RESET enable_sort")
        conn.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(sql.Identifier(_COPY)))
    return result


def _build_copy(conn: Connection, model: str, result: dict[str, JsonValue]) -> None:
    table = sql.Identifier(_COPY)
    conn.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(table))
    conn.execute(
        sql.SQL(
            "CREATE TABLE {} AS SELECT hash, embedding::halfvec(1024) AS embedding "
            "FROM chunk_embedding WHERE model = {}"
        ).format(table, sql.Literal(model))
    )
    conn.execute("SET maintenance_work_mem = '512MB'")
    started = time.perf_counter()
    conn.execute(
        sql.SQL("CREATE INDEX ON {} USING hnsw (embedding halfvec_cosine_ops)").format(table)
    )
    result["hnsw_build_s"] = round(time.perf_counter() - started, 1)
    conn.execute(sql.SQL("ANALYZE {}").format(table))
    size = conn.execute("SELECT pg_indexes_size(%s::regclass)", [_COPY]).fetchone()
    result["hnsw_index_bytes"] = size[0] if size else None


def _approximate(
    conn: Connection,
    queries: Sequence[tuple[str, date]],
    exact: Sequence[Sequence[bytes]],
    ef_search: int,
    iterative: str,
) -> JsonValue:
    conn.execute(sql.SQL("SET hnsw.ef_search = {}").format(sql.Literal(ef_search)))
    conn.execute(sql.SQL("SET hnsw.iterative_scan = {}").format(sql.Literal(iterative)))
    plan = conn.execute(
        "EXPLAIN " + _APPROXIMATE, {"vector": queries[0][0], "on": queries[0][1]}
    ).fetchall()
    if not any("Index Scan using retrieval_hnsw" in line[0] for line in plan):
        raise RuntimeError("the plan does not use the HNSW index:\n" + str(plan))
    seconds: list[float] = []
    recalls: list[float] = []
    returned: list[int] = []
    for (literal, on), wanted in zip(queries, exact, strict=True):
        started = time.perf_counter()
        rows = conn.execute(_APPROXIMATE, {"vector": literal, "on": on}).fetchall()
        seconds.append(time.perf_counter() - started)
        returned.append(len(rows))
        recalls.append(len(set(wanted) & {row[0] for row in rows}) / len(wanted))
    return {
        "ef_search": ef_search,
        "iterative_scan": iterative,
        "recall@50": round(float(np.mean(recalls)), 4),
        "lowest_recall@50": round(min(recalls), 4),
        "mean_rows_returned": round(float(np.mean(returned)), 1),
        "latency_s": {**percentiles(seconds)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedder", default=BGE_M3.name)
    arguments = parser.parse_args()
    settings = Settings.load()
    embedder = load_embedder(arguments.embedder)
    queries = [
        (embedder.encode_query(query.prompt), query.on)
        for query in fiscalqa_queries(settings.data_dir)
    ]
    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        result = compare(conn, embedder.key, queries)
    update_report(f"exact against HNSW: {embedder.key}", result, REPORT_PATH)
    print(result)


if __name__ == "__main__":
    main()
