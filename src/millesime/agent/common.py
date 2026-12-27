"""What the three systems share, so that comparing them says something about control flow."""

from collections.abc import Collection, Mapping, Sequence
from datetime import date
from typing import Protocol

from pydantic import JsonValue

from millesime.agent.outcome import HitRef
from millesime.agent.trace import Trace
from millesime.answer.context import Passage
from millesime.answer.verifier import Versions
from millesime.dates import AsOf, resolve
from millesime.retrieval.hits import Hit
from millesime.store.query import ArticleVersion

MODEL = "claude-haiku-5-5"
PASSAGES = 8
# Articles asked of the retriever for each query.
DEPTH = 20
# The resolver gives 0.3 to a guess among competing dates.
_MIN_CONFIDENCE = 0.4

Ranked = Mapping[date, Sequence[Hit]]


class Articles(Versions, Protocol):
    """What is read of `millesime.store.query.Store`."""

    def find(
        self, num: str, on: date | None = None, code_id: str | None = None
    ) -> list[ArticleVersion]: ...


def resolve_date(question: str, today: date, trace: Trace) -> AsOf:
    with trace.step("resolve_date") as note:
        as_of = resolve(question, today, trace.llm)
        if as_of.kind != "missing" and as_of.confidence < _MIN_CONFIDENCE:
            as_of = as_of.model_copy(update={"kind": "missing", "dates": ()})
        dates = ", ".join(on.isoformat() for on in as_of.dates)
        note.summary = f"{as_of.kind}: {dates}" if dates else "no usable date"
        note.detail = as_of.model_dump(mode="json")
    return as_of


def found_detail(ranked: Ranked) -> dict[str, JsonValue]:
    """The versions a search returned, best first, for the reader of a run."""
    return {
        on.isoformat(): [f"{hit.num} {hit.version_id}" for hit in hits]
        for on, hits in ranked.items()
    }


def passage_detail(shown: Sequence[Passage]) -> list[JsonValue]:
    return [passage.model_dump(mode="json", exclude={"excerpts"}) for passage in shown]


def hit_refs(
    shown: Sequence[Passage], ranked: Ranked, searched: Mapping[date, Collection[str]]
) -> tuple[HitRef, ...]:
    """`ranked` holds what the passages were chosen from, `searched` the versions a search gave."""
    refs: list[HitRef] = []
    for rank, passage in enumerate(shown, start=1):
        for on, hits in ranked.items():
            hit = next((h for h in hits if h.version_id == passage.version_id), None)
            if hit is None:
                continue
            from_search = passage.version_id in searched.get(on, ())
            refs.append(
                HitRef(
                    cid=hit.cid,
                    version_id=hit.version_id,
                    chunk_hash=hit.chunk_hash.hex(),
                    rank=rank,
                    score=hit.score if from_search else None,
                    on=on,
                    origin="search" if from_search else "lookup",
                )
            )
    return tuple(refs)


def versions_in(ranked: Ranked) -> dict[date, set[str]]:
    return {on: {hit.version_id for hit in hits} for on, hits in ranked.items()}
