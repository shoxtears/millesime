"""Ask a model for the date when the words alone do not settle it, and check its answer."""

import re
from datetime import date
from typing import Literal

from pydantic import BaseModel, JsonValue, ValidationError

from millesime.dates.computable import computable
from millesime.llm import LLM, LLMRequest

_MODEL = "claude-haiku-5-5"
_MAX_TOKENS = 2_000
_CONFIDENCE = 0.7

_SYSTEM = """\
You are given a question in French about tax law. Say which date's law it asks about.

- "point": one date. "compare": two dates, in the order the question gives them.
- "missing": the question does not let you work out the date. Prefer this to a guess.
- "words": copy, character for character, the part of the question each date comes from, with the
  written date and any duration you counted from it.
- Ignore dates that name a text (loi du ...), dates that are a condition of the rule, and the day
  the question is asked when an event carries the date.
- A month or a year alone stands for its first day, a year of income (revenus de) for 31
  December. Today is given; use it only for words that
  refer to it."""

_SCHEMA: dict[str, JsonValue] = {
    "type": "object",
    "properties": {
        "kind": {"type": "string", "enum": ["point", "compare", "missing"]},
        "dates": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "date": {"type": "string", "format": "date"},
                    "words": {"type": "string"},
                },
                "required": ["date", "words"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["kind", "dates"],
    "additionalProperties": False,
}


class _Dated(BaseModel):
    date: date
    words: str


class _Reply(BaseModel):
    kind: Literal["point", "compare", "missing"]
    dates: list[_Dated]


class Proposal(BaseModel, frozen=True):
    """Dates the model gave that hold up, with the words of the question behind each."""

    dates: tuple[date, ...]
    evidence: tuple[str, ...]
    confidence: float


def ask(question: str, today: date, llm: LLM) -> Proposal | None:
    """None when the model finds no date or gives one that cannot be checked."""
    response = llm.call(
        LLMRequest(
            model=_MODEL,
            system=_SYSTEM,
            prompt=f"Today: {today.isoformat()}\nQuestion: {question}",
            max_tokens=_MAX_TOKENS,
            effort="low",
            json_schema=_SCHEMA,
            stage="dates",
        )
    )
    if response.stop_reason != "end_turn":
        return None
    try:
        reply = _Reply.model_validate_json(response.text)
    except ValidationError:
        return None
    if len(reply.dates) != {"point": 1, "compare": 2, "missing": 0}[reply.kind] or not reply.dates:
        return None

    evidence: list[str] = []
    for item in reply.dates:
        words = _quoted(item.words, question)
        if words is None or not computable(item.date, words, question, today):
            return None
        evidence.append(words)
    return Proposal(
        dates=tuple(item.date for item in reply.dates),
        evidence=tuple(evidence),
        confidence=_CONFIDENCE,
    )


def _quoted(words: str, question: str) -> str | None:
    """The stretch of the question these words copy, spacing and apostrophes aside."""
    tokens = words.split()
    if not tokens:
        return None
    pattern = r"\s+".join(re.sub("['\u2019]", "['\u2019]", re.escape(token)) for token in tokens)
    match = re.search(pattern, question, re.IGNORECASE)
    return match[0] if match else None
