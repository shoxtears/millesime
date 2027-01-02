"""Spans for the database searches and the reranking, added from outside.

The modules that search are not touched: the result cache hashes their source.
"""

from collections.abc import Sequence
from typing import Any, Self

import psycopg
from psycopg.abc import Params
from psycopg.rows import TupleRow

from millesime import tracing
from millesime.retrieval import candidates
from millesime.retrieval.rerank import Reranker

_SEARCHES: dict[object, str] = {
    candidates._BM25_CHUNKS: "bm25",  # pyright: ignore[reportPrivateUsage]
    candidates._BM25_ARTICLES: "bm25",  # pyright: ignore[reportPrivateUsage]
    candidates._DENSE_CHUNKS: "dense",  # pyright: ignore[reportPrivateUsage]
    candidates._DENSE_ARTICLES: "dense",  # pyright: ignore[reportPrivateUsage]
}


class TracedCursor(psycopg.Cursor[TupleRow]):
    """A cursor factory for the retriever's connection: one span a query, with its row count."""

    def execute(
        self,
        query: Any,  # noqa: ANN401 - the base takes a string or a template
        params: Params | None = None,
        *,
        prepare: bool | None = None,
        binary: bool | None = None,
    ) -> Self:
        # The other query of a search reads the passages of the chunks found.
        name = _SEARCHES.get(query, "passages")
        with tracing.span(f"db {name}", "RETRIEVER", {"db.system.name": "postgresql"}) as span:
            super().execute(query, params, prepare=prepare, binary=binary)
            tracing.put(span, {"millesime.passages.out": self.rowcount})
        return self


def trace_connection(connection: psycopg.Connection[Any]) -> None:
    connection.cursor_factory = TracedCursor


class TracedReranker:
    def __init__(self, reranker: Reranker) -> None:
        self.key = reranker.key
        self._reranker = reranker

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        attributes = {"reranker.model_name": self.key, "millesime.passages.in": len(passages)}
        with tracing.span("rerank", "RERANKER", attributes) as span:
            scores = self._reranker.score(query, passages)
            tracing.put(span, {"millesime.passages.out": len(scores)})
        return scores
