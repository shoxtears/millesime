"""Which versions the agent reads: several searches merged, then cut to the common limit."""

from collections.abc import Collection, Sequence
from datetime import date

from millesime.agent.common import Articles
from millesime.answer.context import Passage, passages
from millesime.retrieval.hits import Hit

_RRF_K = 60
# A version found by many queries would otherwise bring the whole article along.
_MAX_CHUNKS = 3

Rankings = dict[date, list[list[Hit]]]
Merged = dict[date, list[Hit]]


def merge(rankings: Rankings, looked_up: Merged) -> Merged:
    """Per date: the looked-up versions, then reciprocal rank fusion over article versions."""
    merged: Merged = {}
    for on in rankings.keys() | looked_up.keys():
        scores: dict[str, float] = {}
        chunks: dict[str, dict[bytes, Hit]] = {}
        for ranking in rankings.get(on, []):
            for rank, hit in enumerate(ranking, start=1):
                scores[hit.version_id] = scores.get(hit.version_id, 0.0) + 1 / (_RRF_K + rank)
                chunks.setdefault(hit.version_id, {}).setdefault(hit.chunk_hash, hit)
        fused = sorted(scores, key=lambda v: (-scores[v], v))
        front = list(dict.fromkeys(hit.version_id for hit in looked_up.get(on, [])))
        for hit in looked_up.get(on, []):
            # A chunk the search chose is more to the point than the article as a whole.
            chunks.setdefault(hit.version_id, {hit.chunk_hash: hit})
        merged[on] = [
            hit
            for version in dict.fromkeys(front + fused)
            for hit in list(chunks[version].values())[:_MAX_CHUNKS]
        ]
    # Sets have no order: the dates must keep theirs for the turns in `passages`.
    return {on: merged[on] for on in sorted(merged)}


def select(
    merged: Merged,
    marked: Sequence[str],
    limit: int,
    store: Articles,
    *,
    rejected: Collection[str] = (),
) -> list[Passage]:
    """The marked versions, filled up with the best of the rest, `rejected` ones last.

    Labels follow the ranking, not the marks: the same versions give the same prompt as a
    single pass.
    """
    chosen: dict[str, None] = {}
    for group in (
        _only(merged, set(marked)),
        _without(merged, set(marked) | set(rejected)),
        merged,
    ):
        for version in _in_turns(group):
            if len(chosen) < limit:
                chosen.setdefault(version)
    return passages(_only(merged, chosen.keys()), limit, store=store)


def _only(merged: Merged, versions: Collection[str]) -> Merged:
    return {on: [h for h in hits if h.version_id in versions] for on, hits in merged.items()}


def _without(merged: Merged, versions: Collection[str]) -> Merged:
    return {on: [h for h in hits if h.version_id not in versions] for on, hits in merged.items()}


def _in_turns(merged: Merged) -> list[str]:
    total = sum(map(len, merged.values()))
    return [passage.version_id for passage in passages(merged, total)]
