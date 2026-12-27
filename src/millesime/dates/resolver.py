"""Let the parser decide when it can; ask the model only when it cannot."""

from datetime import date
from typing import Literal

from millesime.dates.horizon import past_horizon
from millesime.dates.model import ask
from millesime.dates.models import AsOf, Candidate, ParseResult
from millesime.dates.parser import parse
from millesime.llm import LLM

# A guess among competing dates must not pass for a reading.
_FALLBACK_CONFIDENCE = 0.3


def resolve(question: str, today: date, llm: LLM | None = None) -> AsOf:
    """The date or dates whose law `question` asks about.

    `missing` is an answer: the caller then asks the user instead of assuming a date.
    """
    parsed = parse(question, today)
    law = _law(parsed)
    if not parsed.unresolved and (len(law) == 1 or parsed.comparison):
        return _as_of(
            tuple(c.date for c in law),
            tuple(c.text for c in law),
            min(c.confidence for c in law),
            "parser",
            today,
        )
    if llm is not None:
        proposal = ask(question, today, llm)
        if proposal is None:
            return _missing("model")
        return _as_of(proposal.dates, proposal.evidence, proposal.confidence, "model", today)
    # An unread phrase may move any date beside it, so only competing full readings are ranked.
    if parsed.unresolved or not law:
        return _missing("parser")
    best = max(law, key=lambda c: c.confidence)
    return _as_of((best.date,), (best.text,), _FALLBACK_CONFIDENCE, "parser", today)


def _law(parsed: ParseResult) -> list[Candidate]:
    """One candidate per day the law is asked for."""
    seen: dict[date, Candidate] = {}
    for candidate in parsed.candidates:
        if candidate.role == "law":
            seen.setdefault(candidate.date, candidate)
    return list(seen.values())


def _as_of(
    dates: tuple[date, ...],
    evidence: tuple[str, ...],
    confidence: float,
    source: Literal["parser", "model"],
    today: date,
) -> AsOf:
    kind: Literal["point", "compare", "future"] = "point" if len(dates) == 1 else "compare"
    # One side past the horizon is enough: today's open text would pass for the law of that day.
    if any(past_horizon(on, today) for on in dates):
        kind = "future"
    return AsOf(kind=kind, dates=dates, evidence=evidence, confidence=confidence, source=source)


def _missing(source: Literal["parser", "model"]) -> AsOf:
    return AsOf(kind="missing", dates=(), evidence=(), confidence=0.0, source=source)
