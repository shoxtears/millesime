"""The demo's example, from the committed recording: what each side answered at each date."""

from collections.abc import Iterable
from pathlib import Path

from pydantic import BaseModel

from millesime.demo.recordings import Recorded, load_recordings
from millesime.quantities import normalise
from millesime.report.corpus import Corpus
from millesime.schema import Answer, Claim

RECORDINGS_PATH = Path("demo/recorded.json")
_GROUP = "farm-deficits@"
_SAID = {"refuse": "no amount (declined)", "ask": "no amount (asked back)"}


class ExampleRow(BaseModel, frozen=True):
    on: str
    law: str | None
    """None when no recorded passage could be checked against the text in force that day."""
    ordinary: str
    millesime: str


def example_rows(root: Path, corpus: Corpus) -> tuple[ExampleRow, ...]:
    entries = load_recordings(root / RECORDINGS_PATH).entries
    found = sorted((e for e in entries if e.id.startswith(_GROUP)), key=lambda e: e.id)
    return tuple(
        ExampleRow(
            on=entry.id.removeprefix(_GROUP),
            law=_law(entry, corpus),
            ordinary=_said(entry.current_text.answer),
            millesime=_said(entry.shipped.answer),
        )
        for entry in found
    )


def _law(entry: Recorded, corpus: Corpus) -> str | None:
    """The amount of a passage that the store says was in force on the day, and that holds it.

    Not typed by hand: the answer only says where to look, the text and its dates are the store's.
    """
    checked = [
        claim
        for answer in (entry.shipped.answer, entry.current_text.answer)
        if answer is not None
        for claim in answer.claims
        if claim.on.isoformat() == entry.id.removeprefix(_GROUP) and _holds(claim, corpus)
    ]
    return _amounts(checked) if checked else None


def _holds(claim: Claim, corpus: Corpus) -> bool:
    cited = corpus.version(claim.version_id)
    if cited is None:
        return False
    current = corpus.in_force(cited.cid, claim.on)
    if current is None or current.version_id != claim.version_id:
        return False
    quote = normalise(claim.quote)
    return normalise(claim.value) in quote and quote in normalise(current.text)


def _amounts(claims: Iterable[Claim]) -> str:
    return " and ".join(dict.fromkeys(f"{c.value} {c.unit}" for c in claims))


def _said(answer: Answer | None) -> str:
    if answer is None:
        return "no amount"
    return _SAID.get(answer.action) or _amounts(answer.claims)
