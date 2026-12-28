"""What a program can refuse in a draft, and in what two readers answered about it."""

import re
from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator
from training.nearcopy import shingles

from millesime.bench.eligibility import FREEZE
from millesime.bench.masking import (
    _date_forms,  # pyright: ignore[reportPrivateUsage]
    article_references,
)
from millesime.challenge.select import FIRST_DAY, Candidate, Corpus, Passage
from millesime.quantities import (
    Quantity,
    Unit,
    find_quantities,
    normalise,
    parse_quantity,
    same_quantity,
)
from millesime.schema import GoldProposition

_COPIED_WORDS = 6
_MAX_QUESTION_CHARS = 600
_MAX_SENTENCES = 3
_SENTENCE_BREAK = re.compile(r"(?<!\bM\.)(?<=[.?!])\s+(?=[A-ZÀÂÉÈÊÎÔÇ])")


def _written(value: object) -> object:
    """Codex writes amounts as JSON numbers; French text reads only a comma as the point."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return value
    return str(value).removesuffix(".0").replace(".", ",")


Value = Annotated[str, BeforeValidator(_written)]


class Proposed(BaseModel, frozen=True):
    version_id: str
    on: str
    value: Value
    unit: str
    subject: str
    condition: str
    span: str


class Draft(BaseModel, frozen=True):
    """The writer's reply."""

    usable: bool
    reason: str
    question: str
    action: Literal["answer", "refuse"]
    on: str
    why: str
    propositions: tuple[Proposed, ...]


class Claimed(BaseModel, frozen=True):
    version_id: str
    value: Value
    unit: str
    quote: str


class Reading(BaseModel, frozen=True):
    """A blind answer."""

    action: Literal["answer", "refuse"]
    claims: tuple[Claimed, ...]


class Shorter(BaseModel, frozen=True):
    value: Value
    unit: str
    quote: str


# What a second wording can repair; anything else is a fault of the material or the gold.
WORDING = frozenset(
    {
        "question_length",
        "ended_article_not_named",
        "article_reference",
        "gold_amount",
        "premise_not_stated",
        "amount_in_question",
        "copies_text",
        "date_not_in_question",
    }
)


class Fault(Exception):
    pass


def _day(written: str) -> date:
    try:
        return date.fromisoformat(written)
    except ValueError:
        raise Fault("unreadable_date") from None


def _quantity(value: str, unit: str) -> Quantity:
    if (quantity := parse_quantity(value, unit)) is None:
        raise Fault("unreadable_amount")
    return quantity


def gold_of(draft: Draft, candidate: Candidate, corpus: Corpus) -> tuple[GoldProposition, ...]:
    """The gold propositions with their offsets. Raises `Fault` with the first reason."""
    if not draft.usable:
        raise Fault("writer_unusable")
    passages = {p.version_id: p for p in candidate.passages}
    if draft.action == "refuse":
        if not candidate.repealed or draft.propositions:
            raise Fault("refusal_not_due")
        if _day(draft.on) != candidate.date:
            raise Fault("date_moved")
        _check_question(draft.question, candidate, (), corpus)
        _check_date(draft.question, candidate.date)
        return ()
    if candidate.repealed:
        raise Fault("answer_about_ended_article")
    if not draft.propositions:
        raise Fault("no_proposition")
    gold = tuple(_proposition(p, passages, corpus) for p in draft.propositions)
    if candidate.target and any(
        p.version_id != candidate.target or p.on != candidate.date for p in gold
    ):
        raise Fault("not_the_target_version_and_date")
    cids = {p.cid for p in gold}
    if candidate.kind == "two_articles" and candidate.passages[1].cid not in cids:
        raise Fault("second_article_unused")
    if candidate.kind != "two_articles" and cids != {candidate.cid}:
        raise Fault("other_article")
    _check_question(draft.question, candidate, gold, corpus)
    days = {p.on for p in gold}
    if len(days) != 1:
        raise Fault("several_gold_dates")
    _check_date(draft.question, days.pop())
    return gold


def _proposition(
    proposed: Proposed, passages: dict[str, Passage], corpus: Corpus
) -> GoldProposition:
    if (passage := passages.get(proposed.version_id)) is None:
        raise Fault("version_not_in_material")
    on = _day(proposed.on)
    if not (
        max(passage.valid_from, FIRST_DAY) <= on <= FREEZE
        and (passage.valid_to is None or on < passage.valid_to)
    ):
        raise Fault("date_outside_version")
    text = corpus.text(proposed.version_id)
    span = normalise(proposed.span)
    if not span or span not in normalise(passage.text) or text.count(span) != 1:
        raise Fault("span")
    wanted = _quantity(proposed.value, proposed.unit)
    if not any(same_quantity(q, wanted) for q in find_quantities(span)):
        raise Fault("amount_not_in_span")
    start = text.index(span)
    return GoldProposition(
        on=on,
        cid=passage.cid,
        version_id=proposed.version_id,
        subject=proposed.subject,
        condition=proposed.condition,
        value=proposed.value,
        unit=Unit(wanted.unit),
        span=span,
        span_start=start,
        span_end=start + len(span),
    )


def _check_question(
    question: str, candidate: Candidate, gold: tuple[GoldProposition, ...], corpus: Corpus
) -> None:
    question = normalise(question)
    if not question or len(question) > _MAX_QUESTION_CHARS:
        raise Fault("question_length")
    if len(_SENTENCE_BREAK.split(question)) > _MAX_SENTENCES:
        raise Fault("question_length")
    numbers = {num for _, num in corpus.numbers}
    if candidate.repealed:
        if candidate.passages[0].num not in question:
            raise Fault("ended_article_not_named")
    elif article_references(question, numbers):
        raise Fault("article_reference")
    stated = find_quantities(question)
    if any(
        same_quantity(found, _quantity(p.value, p.unit.value)) for found in stated for p in gold
    ):
        raise Fault("gold_amount")
    if candidate.wrong_value:
        wrong = _quantity(candidate.wrong_value, candidate.wrong_unit)
        if not any(same_quantity(found, wrong) for found in stated):
            raise Fault("premise_not_stated")
    elif stated and not candidate.repealed:
        raise Fault("amount_in_question")
    size = _COPIED_WORDS + 1
    asked = shingles(question, size)
    if any(asked & shingles(corpus.text(p.version_id), size) for p in candidate.passages):
        raise Fault("copies_text")


def _check_date(question: str, day: date) -> None:
    """The question holds the whole date of the gold, written as French writes one. Whether our
    own date reader can settle the question plays no part: that would favour our system.
    """
    text = normalise(question)
    for form in _date_forms(day):
        words = r"\s+".join(map(re.escape, form.split()))
        if re.search(rf"(?<![\w/.-]){words}(?![\w/]|[.-]\d)", text, re.IGNORECASE):
            return
    raise Fault("date_not_in_question")


def agrees(
    reading: Reading | None,
    gold: tuple[GoldProposition, ...],
) -> bool:
    """Both refuse, or every gold amount is claimed from its version with a quote of its span,
    and the first claim, which the reader was told is its answer, is one of them.
    """
    if reading is None:
        return False
    if not gold:
        return reading.action == "refuse"
    return (
        reading.action == "answer"
        and all(any(_claims(claim, p) for claim in reading.claims) for p in gold)
        and any(_claims(reading.claims[0], p) for p in gold)
    )


def _claims(claim: Claimed, proposition: GoldProposition) -> bool:
    stated = parse_quantity(claim.value, claim.unit)
    wanted = parse_quantity(proposition.value, proposition.unit)
    quote, span = normalise(claim.quote), proposition.span
    return (
        claim.version_id == proposition.version_id
        and stated is not None
        and wanted is not None
        and same_quantity(stated, wanted)
        and bool(quote)
        and (quote in span or span in quote)
    )


def trap_holds(
    shorter: Shorter | None, candidate: Candidate, gold: tuple[GoldProposition, ...]
) -> bool:
    """The shortcut leads to another amount. With two articles it may lead to none."""
    if shorter is None:
        return False
    if not shorter.value.strip():
        return candidate.kind == "two_articles"
    stated = parse_quantity(shorter.value, shorter.unit)
    if stated is None:
        return False
    if not gold:
        return True
    answer = parse_quantity(gold[0].value, gold[0].unit)
    assert answer is not None
    return not same_quantity(stated, answer)
