"""Reciprocal rank fusion: joins rankings whose scores cannot be compared."""

from collections.abc import Sequence

RRF_K = 60


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[bytes]], k: int = RRF_K
) -> list[tuple[bytes, float]]:
    """Each ranking adds 1 / (k + rank), ranks from 1; equal sums are ordered by hash."""
    scores: dict[bytes, float] = {}
    for ranking in rankings:
        for rank, digest in enumerate(ranking, start=1):
            scores[digest] = scores.get(digest, 0.0) + 1 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))
