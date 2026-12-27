"""One model call from passages to an `Answer`. The verifier, not this module, judges it."""

from collections.abc import Sequence
from datetime import date
from typing import Literal

from pydantic import BaseModel, ValidationError

from millesime.answer.context import Passage
from millesime.answer.prompt import (
    SCHEMA,
    SYSTEM,
    UNDATED_SCHEMA,
    UNDATED_SYSTEM,
    user_prompt,
)
from millesime.answer.verifier import Violation
from millesime.dates.models import AsOf
from millesime.llm import LLM, LLMRequest, LLMResponse
from millesime.schema import Action, Answer, Claim

# Thinking counts against the limit: a tight one cuts answers off.
MAX_TOKENS = 4000
# Sample number of the second request, out of the range of the repeated samples of a run.
_RETRY_OFFSET = 100

ASK_REASON = (
    "La question ne permet pas de savoir à quelle date le droit s'apprécie. Précisez la date."
)
FUTURE_REASON = (
    "La date demandée est postérieure à aujourd'hui : le texte applicable à cette date n'est "
    "pas connu."
)
FUTURE_SEVERAL_REASON = (
    "Au moins une des dates demandées est postérieure à aujourd'hui : le texte applicable à "
    "cette date n'est pas connu."
)
NO_PASSAGE_REASON = "Aucun article du corpus ne correspond à la question pour la date demandée."
UNDATED_NO_PASSAGE_REASON = "Aucun article du corpus ne correspond à la question."

Failure = Literal["refusal", "cut_off", "invalid"]


class Drafted(BaseModel, frozen=True):
    answer: Answer | None
    passages: tuple[Passage, ...]
    failure: Failure | None
    calls: tuple[LLMResponse, ...]


class _Claim(BaseModel):
    passage: str
    on: date | None = None
    subject: str
    condition: str
    value: str
    unit: Literal["%", "€", "F", "an", "mois", "jour", "heure"]
    quote: str


class _Reply(BaseModel):
    action: Action
    claims: list[_Claim]
    reason: str


def draft(
    question: str,
    as_of: AsOf,
    passages: Sequence[Passage],
    llm: LLM,
    *,
    model: str,
    sample: int = 0,
    feedback: Sequence[Violation] = (),
    stage: str = "answer",
    dated: bool = True,
    note: str = "",
) -> Drafted:
    """Without a usable date or a passage there is nothing for a model to decide.

    Without `dated`, the model is told nothing about dates and every claim gets the one date
    of `as_of`. `note` is a last paragraph of the prompt; empty, the prompt is as without it.
    """
    if not dated and len(as_of.dates) > 1:
        raise ValueError("a draft without dates answers for one date")
    shown = tuple(passages)
    if as_of.kind == "missing":
        answer = Answer(action="ask", reason=ASK_REASON)
        return Drafted(answer=answer, passages=shown, failure=None, calls=())
    if as_of.kind == "future" or not shown:
        absent = NO_PASSAGE_REASON if dated else UNDATED_NO_PASSAGE_REASON
        future = FUTURE_REASON if len(as_of.dates) == 1 else FUTURE_SEVERAL_REASON
        reason = future if as_of.kind == "future" else absent
        answer = Answer(action="refuse", reason=reason)
        return Drafted(answer=answer, passages=shown, failure=None, calls=())

    lines = [_line(v) for v in feedback]
    prompt = user_prompt(question, as_of.dates, shown, lines, dated=dated)
    if note:
        prompt = f"{prompt}\n\n{note}"
    calls: list[LLMResponse] = []
    for attempt_sample in (sample, sample + _RETRY_OFFSET):
        response = llm.call(
            LLMRequest(
                model=model,
                system=SYSTEM if dated else UNDATED_SYSTEM,
                prompt=prompt,
                max_tokens=MAX_TOKENS,
                effort="low",
                json_schema=SCHEMA if dated else UNDATED_SCHEMA,
                sample=attempt_sample,
                stage=stage,
            )
        )
        calls.append(response)
        failure: Failure | None = None
        answer = None
        if response.stop_reason == "refusal":
            failure = "refusal"
        elif response.stop_reason in ("max_tokens", "model_context_window_exceeded"):
            failure = "cut_off"
        else:
            answer = _read(response, as_of, shown, dated=dated)
            if answer is None:
                continue
        return Drafted(answer=answer, passages=shown, failure=failure, calls=tuple(calls))
    return Drafted(answer=None, passages=shown, failure="invalid", calls=tuple(calls))


def _read(
    response: LLMResponse, as_of: AsOf, passages: Sequence[Passage], *, dated: bool
) -> Answer | None:
    """None when the reply is not an answer over these passages and dates."""
    if response.stop_reason != "end_turn":
        return None
    versions = {passage.label: passage.version_id for passage in passages}
    try:
        reply = _Reply.model_validate_json(response.text)
        days = [c.on if dated else as_of.dates[0] for c in reply.claims]
        if any(c.passage not in versions for c in reply.claims):
            return None
        if any(on not in as_of.dates for on in days):
            return None
        claims = tuple(
            Claim(
                on=on,
                version_id=versions[c.passage],
                subject=c.subject,
                condition=c.condition,
                value=c.value,
                unit=c.unit,
                quote=c.quote,
            )
            for c, on in zip(reply.claims, days, strict=True)
            if on is not None
        )
        return Answer(action=reply.action, claims=claims, reason=reply.reason)
    except ValidationError:
        return None


def _line(violation: Violation) -> str:
    where = "" if violation.claim is None else f"affirmation {violation.claim + 1} : "
    return f"{where}{violation.detail}"
