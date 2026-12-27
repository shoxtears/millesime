"""What every arm returns."""

from dataclasses import dataclass
from datetime import date
from typing import Protocol


@dataclass(frozen=True, slots=True)
class DateRange:
    """The days a version applies, `end` excluded; None when it still applies."""

    start: date
    end: date | None

    def __contains__(self, on: date) -> bool:
        return self.start <= on and (self.end is None or on < self.end)


@dataclass(frozen=True, slots=True)
class Hit:
    cid: str
    version_id: str
    num: str
    code_id: str
    chunk_hash: bytes
    text: str
    """The chunk without its prefix, so that a quote from it is found in the version's text."""
    score: float
    valid: DateRange
    context: str = ""
    """The chunk's prefix: titles, the introductory line and the table header above `text`."""


class Retriever(Protocol):
    name: str
    requires_date: bool

    def search(self, query: str, as_of: date | None, k: int) -> list[Hit]:
        """The best `k` articles, one hit each, best first."""
        ...
