"""`hybrid+rerank` with a cross-encoder that does not always read all its chunks.

A policy says how far down the fused order it reads. The chunks it read are ordered by its
score, the others follow in fused order, so there are as many articles as at full depth. The
score of a pair does not depend on the depth, so one scoring of all the chunks is enough to
replay every policy.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Protocol

from millesime.index.embed import Embedder
from millesime.retrieval.arms import (
    RERANK_DEPTH,
    Hybrid,
    _rank,  # pyright: ignore[reportPrivateUsage]
    _required,  # pyright: ignore[reportPrivateUsage]
)
from millesime.retrieval.candidates import Connection, Passage, passages
from millesime.retrieval.hits import Hit
from millesime.retrieval.rerank import Reranker

FIXED_DEPTHS = (0, 8, 16, RERANK_DEPTH)
ADAPTIVE_STEPS = (8, 16, RERANK_DEPTH)
THRESHOLDS = (0.5, 0.8, 0.9, 0.95, 0.99)


@dataclass(frozen=True, slots=True)
class Policy:
    """Read up to each of `steps` in turn, and stop once the best score reaches `threshold`."""

    steps: tuple[int, ...]
    threshold: float | None = None

    @property
    def name(self) -> str:
        if self.threshold is None:
            return f"fixed-{self.steps[-1]}"
        return f"adaptive-{self.threshold}"


FULL = Policy((RERANK_DEPTH,))
POLICIES = (
    *(Policy((depth,)) for depth in FIXED_DEPTHS),
    *(Policy(ADAPTIVE_STEPS, threshold) for threshold in THRESHOLDS),
)


class Chunk(Protocol):
    """A chunk as part of one article; a chunk that two articles share is given twice."""

    @property
    def hash(self) -> bytes: ...

    @property
    def cid(self) -> str: ...


def read_scores(
    policy: Policy, count: int, score: Callable[[int, int], Sequence[float]]
) -> list[float]:
    """The scores of the chunks the policy reads, of `count` in fused order.

    `score(start, end)` scores that slice; it is asked for each slice once.
    """
    read: list[float] = []
    for step in policy.steps:
        end = min(step, count)
        if end > len(read):
            read += score(len(read), end)
        if policy.threshold is not None and read and max(read) >= policy.threshold:
            break
    return read


def arrange[C: Chunk](
    fused: Sequence[bytes], chunks: Sequence[C], scores: Sequence[float]
) -> list[C]:
    """One chunk per article, best first. `scores` are those of the first chunks of `fused`."""
    read = dict(zip(fused, scores, strict=False))
    position = {digest: index for index, digest in enumerate(fused)}

    def order(chunk: C) -> tuple[bool, float, bytes, str]:
        if chunk.hash in read:
            return False, -read[chunk.hash], chunk.hash, chunk.cid
        return True, position[chunk.hash], chunk.hash, chunk.cid

    best: dict[str, C] = {}
    for chunk in sorted(chunks, key=order):
        best.setdefault(chunk.cid, chunk)
    return list(best.values())


class Retriever(Hybrid):
    """Scores batch by batch as the policy goes, so that the time of a search is real.

    A hit the cross-encoder did not read scores 0.
    """

    def __init__(
        self, conn: Connection, embedder: Embedder, reranker: Reranker, policy: Policy
    ) -> None:
        super().__init__(conn, embedder)
        self._reranker = reranker
        self._policy = policy
        # Named after the policy: a fixed depth is not to be recorded as adaptive.
        self.name = f"hybrid+rerank+{policy.name}"

    def candidates(self, query: str, on: date) -> tuple[list[bytes], list[Passage]]:
        """The chunks a full depth would read, in fused order, and their articles."""
        fused = [digest for digest, _ in self._fused(query, on)[:RERANK_DEPTH]]
        found = passages(self._conn, fused, on)
        held = {passage.hash for passage in found}
        return [digest for digest in fused if digest in held], found

    def search(self, query: str, as_of: date | None, k: int) -> list[Hit]:
        on = _required(as_of, self.name)
        ordered, found = self.candidates(query, on)
        texts = {passage.hash: passage.content for passage in found}
        scores = read_scores(
            self._policy,
            len(ordered),
            lambda start, end: self._reranker.score(query, [texts[d] for d in ordered[start:end]]),
        )
        read = dict(zip(ordered, scores, strict=False))
        return [
            _rank([passage], {passage.hash: read.get(passage.hash, 0.0)}, 1)[0]
            for passage in arrange(ordered, found, scores)[:k]
        ]
