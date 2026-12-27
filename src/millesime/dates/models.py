"""What the parser reads in a question and what the resolver concludes from it."""

from datetime import date
from typing import Literal

from pydantic import BaseModel

Role = Literal["law", "title", "condition", "observation"]


class Candidate(BaseModel, frozen=True):
    """One date the question states; `start` and `end` are offsets into the question."""

    date: date
    start: int
    end: int
    text: str
    role: Role
    rule: str
    confidence: float


class ParseResult(BaseModel, frozen=True):
    """`unresolved` holds date words the parser saw but cannot turn into a date."""

    candidates: tuple[Candidate, ...]
    unresolved: tuple[str, ...]
    comparison: bool


class AsOf(BaseModel, frozen=True):
    kind: Literal["point", "compare", "future", "missing"]
    dates: tuple[date, ...]
    evidence: tuple[str, ...]
    confidence: float
    source: Literal["parser", "model"]
