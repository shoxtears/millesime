"""The arms of PREREG section 4 and how they are built."""

from collections.abc import Sequence
from datetime import date

from millesime.config import Settings
from millesime.index.embed import Embedder
from millesime.retrieval.candidates import (
    Connection,
    Passage,
    bm25_articles,
    bm25_chunks,
    dense_articles,
    dense_chunks,
    passages,
)
from millesime.retrieval.fusion import reciprocal_rank_fusion
from millesime.retrieval.hits import DateRange, Hit, Retriever
from millesime.retrieval.lookup import RegexLookup
from millesime.retrieval.rerank import CrossEncoderReranker, Reranker

# Chunks each side brings to the fusion, and fused chunks the cross-encoder reads.
FUSION_DEPTH = 50
RERANK_DEPTH = 40

ARMS = (
    "regex-lookup",
    "static-dense",
    "bm25",
    "dense",
    "hybrid",
    "hybrid+rerank",
    "hybrid+rerank+tuned",
)
DATED_ARMS = ("bm25", "dense", "hybrid", "hybrid+rerank")


def build(
    name: str,
    conn: Connection,
    *,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    today: date | None = None,
) -> Retriever:
    """An arm over the store behind `conn`.

    Dense arms need `embedder`; for `hybrid+rerank+tuned` it is the tuned one. Without
    `reranker` the reranking arms load the pinned cross-encoder.
    """
    if name not in ARMS:
        raise ValueError(f"unknown arm {name!r}; known: {', '.join(ARMS)}")
    if name == "regex-lookup":
        return RegexLookup(conn)
    if name == "bm25":
        return Bm25(conn)
    if embedder is None:
        raise ValueError(f"the arm {name!r} needs an embedder")
    if name == "static-dense":
        return StaticDense(conn, embedder, today or Settings.load().today)
    if name == "dense":
        return Dense(conn, embedder)
    if name == "hybrid":
        return Hybrid(conn, embedder)
    reranker = reranker or CrossEncoderReranker(Settings.load().local_dir)
    return HybridRerank(conn, embedder, reranker, name)


class Bm25:
    name = "bm25"
    requires_date = True

    def __init__(self, conn: Connection) -> None:
        self._conn = conn

    def search(self, query: str, as_of: date | None, k: int) -> list[Hit]:
        on = _required(as_of, self.name)
        return _best_per_article(self._conn, bm25_articles(self._conn, query, on, k), on, k)


class Dense:
    name = "dense"
    requires_date = True

    def __init__(self, conn: Connection, embedder: Embedder) -> None:
        self._conn = conn
        self._embedder = embedder

    def search(self, query: str, as_of: date | None, k: int) -> list[Hit]:
        return self._search(query, _required(as_of, self.name), k)

    def _search(self, query: str, on: date, k: int) -> list[Hit]:
        vector = self._embedder.encode_query(query)
        scored = dense_articles(self._conn, self._embedder.key, vector, on, k)
        return _best_per_article(self._conn, scored, on, k)


class StaticDense(Dense):
    """What a system without dates would do: always the text in force today."""

    name = "static-dense"
    requires_date = False

    def __init__(self, conn: Connection, embedder: Embedder, today: date) -> None:
        super().__init__(conn, embedder)
        self._today = today

    def search(self, query: str, as_of: date | None, k: int) -> list[Hit]:
        return self._search(query, self._today, k)


class Hybrid:
    name = "hybrid"
    requires_date = True

    def __init__(self, conn: Connection, embedder: Embedder) -> None:
        self._conn = conn
        self._embedder = embedder

    def search(self, query: str, as_of: date | None, k: int) -> list[Hit]:
        on = _required(as_of, self.name)
        return _best_per_article(self._conn, self._fused(query, on), on, k)

    def _fused(self, query: str, on: date) -> list[tuple[bytes, float]]:
        lexical = bm25_chunks(self._conn, query, on, FUSION_DEPTH)
        vector = self._embedder.encode_query(query)
        dense = dense_chunks(self._conn, self._embedder.key, vector, on, FUSION_DEPTH)
        return reciprocal_rank_fusion([[d for d, _ in lexical], [d for d, _ in dense]])


class HybridRerank(Hybrid):
    def __init__(
        self,
        conn: Connection,
        embedder: Embedder,
        reranker: Reranker,
        name: str = "hybrid+rerank",
    ) -> None:
        super().__init__(conn, embedder)
        self._reranker = reranker
        self.name = name

    def search(self, query: str, as_of: date | None, k: int) -> list[Hit]:
        on = _required(as_of, self.name)
        fused = [digest for digest, _ in self._fused(query, on)[:RERANK_DEPTH]]
        found = passages(self._conn, fused, on)
        texts = {passage.hash: passage.content for passage in found}
        ordered = [digest for digest in fused if digest in texts]
        scores = self._reranker.score(query, [texts[digest] for digest in ordered])
        return _rank(found, dict(zip(ordered, scores, strict=True)), k)


def _required(as_of: date | None, arm: str) -> date:
    if as_of is None:
        raise ValueError(f"the arm {arm!r} needs a date")
    return as_of


def _best_per_article(
    conn: Connection, scored: Sequence[tuple[bytes, float]], on: date, k: int
) -> list[Hit]:
    scores = dict(scored)
    return _rank(passages(conn, list(scores), on), scores, k)


def _rank(found: Sequence[Passage], scores: dict[bytes, float], k: int) -> list[Hit]:
    """An article scores as its best chunk; equal scores are ordered by hash."""
    best: dict[str, Hit] = {}
    for passage in sorted(found, key=lambda p: (-scores[p.hash], p.hash, p.cid)):
        best.setdefault(
            passage.cid,
            Hit(
                cid=passage.cid,
                version_id=passage.version_id,
                num=passage.num,
                code_id=passage.code_id,
                chunk_hash=passage.hash,
                text=passage.body,
                score=scores[passage.hash],
                valid=DateRange(passage.valid_from, passage.valid_to),
                context=passage.prefix,
            ),
        )
    return list(best.values())[:k]
