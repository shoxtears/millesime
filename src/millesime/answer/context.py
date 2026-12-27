"""The passages a model reads: a label each, so that it never handles version ids."""

from collections.abc import Mapping, Sequence
from datetime import date
from typing import Protocol

from pydantic import BaseModel

from millesime.data.corpus import CODE_NAMES


class Hit(Protocol):
    """What is read of a retrieval hit (`millesime.retrieval.Hit`)."""

    @property
    def version_id(self) -> str: ...
    @property
    def num(self) -> str: ...
    @property
    def code_id(self) -> str: ...
    @property
    def text(self) -> str: ...


class Passage(BaseModel, frozen=True):
    """`in_force` holds the asked dates whose search returned this version."""

    label: str
    version_id: str
    num: str
    code: str
    in_force: tuple[date, ...]
    text: str


def passages(hits_by_date: Mapping[date, Sequence[Hit]], limit: int) -> list[Passage]:
    """At most `limit` versions, the dates taking turns so that neither crowds out the other.

    A turn adds the date's best version that is not chosen yet: a version both dates share
    must not use up the share of one of them.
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
        _passage(f"P{rank}", hit, hits_by_date) for rank, hit in enumerate(chosen.values(), start=1)
    ]


def _passage(label: str, hit: Hit, hits_by_date: Mapping[date, Sequence[Hit]]) -> Passage:
    found = {
        on: [h.text for h in hits if h.version_id == hit.version_id]
        for on, hits in hits_by_date.items()
    }
    # Two searches may have returned different chunks of the same version.
    texts = dict.fromkeys(text for chunks in found.values() for text in chunks)
    return Passage(
        label=label,
        version_id=hit.version_id,
        num=hit.num,
        code=CODE_NAMES.get(hit.code_id, hit.code_id),
        in_force=tuple(on for on, chunks in found.items() if chunks),
        text="\n".join(texts),
    )
