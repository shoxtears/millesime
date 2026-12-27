"""What changed between two texts, word by word, with the amounts marked."""

from collections.abc import Sequence
from difflib import SequenceMatcher
from typing import Literal

from pydantic import BaseModel

from millesime.quantities import Quantity, find_quantities

Kind = Literal["equal", "delete", "insert"]


class Span(BaseModel, frozen=True):
    """Offsets into the text of the segment."""

    start: int
    end: int


class Segment(BaseModel, frozen=True):
    """The equal and deleted segments joined by spaces give the old text; equal and inserted
    ones the new text."""

    kind: Kind
    text: str
    amounts: tuple[Span, ...]


def diff_words(old: str, new: str) -> list[Segment]:
    """Both texts are words joined by one space, as `article_text` builds them."""
    before, after = old.split(" "), new.split(" ")
    old_side = _Side(before, find_quantities(old))
    new_side = _Side(after, find_quantities(new))
    segments: list[Segment] = []
    matcher = SequenceMatcher(a=before, b=after, autojunk=False)
    for operation, i, j, k, m in matcher.get_opcodes():
        if operation == "equal":
            segments.append(new_side.segment("equal", k, m))
            continue
        if i < j:
            segments.append(old_side.segment("delete", i, j))
        if k < m:
            segments.append(new_side.segment("insert", k, m))
    return segments


class _Side:
    def __init__(self, words: Sequence[str], amounts: Sequence[Quantity]) -> None:
        self._words = words
        self._amounts = amounts
        self._starts = [0]
        for word in words:
            self._starts.append(self._starts[-1] + len(word) + 1)

    def segment(self, kind: Kind, first: int, stop: int) -> Segment:
        """An amount cut by a change is marked in each of its parts."""
        text = " ".join(self._words[first:stop])
        start = self._starts[first]
        end = start + len(text)
        spans = tuple(
            Span(start=max(a.start, start) - start, end=min(a.end, end) - start)
            for a in self._amounts
            if a.start < end and a.end > start
        )
        return Segment(kind=kind, text=text, amounts=spans)
