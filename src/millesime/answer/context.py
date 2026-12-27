"""The passages a model reads: a label each, so that it never handles version ids."""

from collections.abc import Mapping, Sequence
from datetime import date
from typing import Protocol

from pydantic import BaseModel

from millesime.answer.verifier import Versions
from millesime.data.corpus import CODE_NAMES


class Period(Protocol):
    """Days a version applies (`millesime.retrieval.hits.DateRange`)."""

    def __contains__(self, on: date, /) -> bool: ...


class Hit(Protocol):
    """What is read of a retrieval hit (`millesime.retrieval.Hit`)."""

    @property
    def cid(self) -> str: ...
    @property
    def version_id(self) -> str: ...
    @property
    def num(self) -> str: ...
    @property
    def code_id(self) -> str: ...
    @property
    def text(self) -> str: ...
    @property
    def valid(self) -> Period: ...
    @property
    def context(self) -> str: ...


class Excerpt(BaseModel, frozen=True):
    """Chunks of a version that stand under one context."""

    context: str
    text: str


class Passage(BaseModel, frozen=True):
    """`in_force` holds the asked dates on which this version applies."""

    label: str
    version_id: str
    num: str
    code: str
    in_force: tuple[date, ...]
    excerpts: tuple[Excerpt, ...]

    @property
    def context(self) -> str:
        return "\n".join(e.context for e in self.excerpts if e.context)

    @property
    def text(self) -> str:
        return "\n".join(e.text for e in self.excerpts)


def passages(
    hits_by_date: Mapping[date, Sequence[Hit]], limit: int, *, store: Versions | None = None
) -> list[Passage]:
    """At most `limit` versions, the dates taking turns so that neither crowds out the other.

    A turn adds the date's best version that is not chosen yet: a version both dates share
    must not use up the share of one of them. A hit carries one period of its version; `store`
    finds the dates covered by another one.
    """
    queues = [iter(hits) for hits in hits_by_date.values()]
    chosen: dict[str, Hit] = {}
    while queues and len(chosen) < limit:
        for queue in list(queues):
            if len(chosen) == limit:
                break
            hit = next((h for h in queue if h.version_id not in chosen), None)
            if hit is None:
                queues.remove(queue)
            else:
                chosen[hit.version_id] = hit
    return [
        _passage(f"P{rank}", hit, hits_by_date, store)
        for rank, hit in enumerate(chosen.values(), start=1)
    ]


def _passage(
    label: str, hit: Hit, hits_by_date: Mapping[date, Sequence[Hit]], store: Versions | None
) -> Passage:
    same = [h for hits in hits_by_date.values() for h in hits if h.version_id == hit.version_id]
    # Two searches may have returned different chunks of the same version. Each context stays
    # with its own lines: two lists of one article can stand under two rates.
    grouped: dict[str, dict[str, None]] = {}
    for found in same:
        grouped.setdefault(found.context, {})[found.text] = None
    return Passage(
        label=label,
        version_id=hit.version_id,
        num=hit.num,
        code=CODE_NAMES.get(hit.code_id, hit.code_id),
        in_force=tuple(
            on
            for on in hits_by_date
            if any(on in h.valid for h in same) or (store is not None and _applies(store, hit, on))
        ),
        excerpts=tuple(
            Excerpt(context=context, text="\n".join(texts)) for context, texts in grouped.items()
        ),
    )


def _applies(store: Versions, hit: Hit, on: date) -> bool:
    current = store.in_force(hit.cid, on)
    return current is not None and current.version_id == hit.version_id
