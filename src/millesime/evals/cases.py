"""Scoring of Millésime-Bench answers against gold, as the evaluation protocol defines it.

A program decides amount, unit, date, version and quote. Whether a condition agrees with gold
and whether the text supports a claim is left to a judge: `claims_to_judge` says which claims,
and scoring takes the verdicts.

The text of a version, here and in gold span offsets, is its canonical text
(`millesime.article_text.article_text`, `ArticleVersion.text`), never the upstream plain
text: that one differs in spaces and table cells, so a correct quote would not be found in it.
"""

from collections.abc import Mapping, Sequence
from datetime import date
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel

from millesime.quantities import (
    Quantity,
    find_quantities,
    normalise,
    parse_quantity,
    same_quantity,
)
from millesime.schema import Answer, BenchCase, Category, Claim, GoldProposition, GoldQuestion

Condition = Literal["consistent", "missing", "contradicts"]
_MIN_OVERLAP = 20
# Left off the ends of a short gold span. Not "%", which is part of the amount.
_END_MARKS = " .,;:!?…()[]«»\"'-\u2013\u2014"


class ReasonCode(StrEnum):
    NO_ANSWER = "no_answer"
    WRONG_ACTION = "wrong_action"
    WRONG_VERSION = "wrong_version"
    WRONG_QUANTITY = "wrong_quantity"
    WRONG_UNIT = "wrong_unit"
    UNREADABLE_AMOUNT = "unreadable_amount"
    QUOTE_NOT_IN_VERSION = "quote_not_in_version"
    QUOTE_OUTSIDE_SPAN = "quote_outside_span"
    QUOTE_WITHOUT_AMOUNT = "quote_without_amount"
    CONDITION_CONTRADICTS = "condition_contradicts"
    CONDITION_MISSING = "condition_missing"
    UNSUPPORTED = "unsupported"
    PROPOSITION_NOT_MET = "proposition_not_met"


# The other codes keep an answer from being grounded without making it wrong.
_ERRORS = frozenset(
    {
        ReasonCode.WRONG_VERSION,
        ReasonCode.WRONG_QUANTITY,
        ReasonCode.WRONG_UNIT,
        ReasonCode.UNREADABLE_AMOUNT,
        ReasonCode.QUOTE_NOT_IN_VERSION,
        ReasonCode.CONDITION_CONTRADICTS,
        ReasonCode.UNSUPPORTED,
    }
)


class Period(BaseModel, frozen=True):
    """A period during which a version applies, `valid_to` excluded."""

    valid_from: date
    valid_to: date | None


class VersionFacts(BaseModel, frozen=True):
    """What the program knows about a version: its canonical text and when it applies."""

    text: str
    periods: tuple[Period, ...]

    def in_force(self, on: date) -> bool:
        return any(
            period.valid_from <= on and (period.valid_to is None or on < period.valid_to)
            for period in self.periods
        )


class Reason(BaseModel, frozen=True):
    """`claim` and `proposition` are positions in the answer and in the gold question."""

    code: ReasonCode
    claim: int | None = None
    proposition: int | None = None


class JudgeItem(BaseModel, frozen=True):
    """What the judge sees. It carries nothing that says which system wrote the claim."""

    question_id: str
    claim_index: int
    claim: Claim
    propositions: tuple[GoldProposition, ...]
    version_text: str


class ClaimJudgement(BaseModel, frozen=True):
    claim_index: int
    condition: Condition
    supported: bool


class JudgementMissing(Exception):
    def __init__(self, question_id: str, claim_index: int) -> None:
        super().__init__(f"question {question_id}: claim {claim_index} has not been judged")
        self.question_id = question_id
        self.claim_index = claim_index


class QuestionScore(BaseModel, frozen=True):
    question_id: str
    grounded: bool
    shown: bool
    error: bool
    reasons: tuple[Reason, ...]


class CaseScore(BaseModel, frozen=True):
    case_id: str
    category: Category
    grounded: bool
    shown: bool
    error: bool
    questions: tuple[QuestionScore, ...]


def claims_to_judge(
    answer: Answer, gold: GoldQuestion, facts: Mapping[str, VersionFacts]
) -> list[JudgeItem]:
    """The claims the program cannot settle: all those without a program-decided error."""
    if gold.action != "answer" or answer.action != "answer":
        return []
    failed = {reason.claim for reason in _program_errors(answer, gold, facts)}
    return [
        JudgeItem(
            question_id=gold.question_id,
            claim_index=index,
            claim=claim,
            propositions=tuple(p for p in gold.propositions if p.version_id == claim.version_id),
            version_text=facts[claim.version_id].text,
        )
        for index, claim in enumerate(answer.claims)
        if index not in failed
    ]


def score_question(
    answer: Answer | None,
    gold: GoldQuestion,
    facts: Mapping[str, VersionFacts],
    judgements: Sequence[ClaimJudgement],
) -> QuestionScore:
    """`answer` is None when the system produced nothing usable: not shown, never grounded."""
    shown = answer is not None and answer.action == "answer"
    if answer is None:
        reasons, error = [Reason(code=ReasonCode.NO_ANSWER)], False
    elif answer.action != gold.action:
        reasons, error = [Reason(code=ReasonCode.WRONG_ACTION)], shown
    elif shown:
        reasons = _check_claims(answer, gold, facts, judgements)
        error = any(reason.code in _ERRORS for reason in reasons)
    else:
        reasons, error = [], False
    unmet = {ReasonCode.NO_ANSWER, ReasonCode.WRONG_ACTION, ReasonCode.PROPOSITION_NOT_MET}
    grounded = not error and not any(reason.code in unmet for reason in reasons)
    return QuestionScore(
        question_id=gold.question_id,
        grounded=grounded,
        shown=shown,
        error=error,
        # Notes about a claim are only of interest when the answer fell short.
        reasons=() if grounded else tuple(reasons),
    )


def score_case(
    answers: Mapping[str, Answer | None],
    case: BenchCase,
    facts: Mapping[str, VersionFacts],
    judgements: Mapping[str, Sequence[ClaimJudgement]],
) -> CaseScore:
    """`answers` and `judgements` are keyed by question id."""
    questions = tuple(
        score_question(answers[gold.question_id], gold, facts, judgements.get(gold.question_id, ()))
        for gold in case.questions
    )
    return CaseScore(
        case_id=case.case_id,
        category=case.category,
        grounded=all(question.grounded for question in questions),
        shown=any(question.shown for question in questions),
        error=any(question.error for question in questions),
        questions=questions,
    )


def _check_claims(
    answer: Answer,
    gold: GoldQuestion,
    facts: Mapping[str, VersionFacts],
    judgements: Sequence[ClaimJudgement],
) -> list[Reason]:
    reasons = _program_errors(answer, gold, facts)
    verdicts = {judgement.claim_index: judgement for judgement in judgements}
    consistent: set[int] = set()
    for item in claims_to_judge(answer, gold, facts):
        index = item.claim_index
        if (verdict := verdicts.get(index)) is None:
            raise JudgementMissing(gold.question_id, index)
        if not verdict.supported:
            reasons.append(Reason(code=ReasonCode.UNSUPPORTED, claim=index))
        if verdict.condition == "contradicts":
            reasons.append(Reason(code=ReasonCode.CONDITION_CONTRADICTS, claim=index))
        elif verdict.condition == "consistent" and verdict.supported:
            consistent.add(index)

    for position, proposition in enumerate(gold.propositions):
        notes: list[Reason] = []
        for index, claim in enumerate(answer.claims):
            if not _states(claim, proposition):
                continue
            if not _overlaps_span(claim.quote, proposition, facts[proposition.version_id].text):
                code = ReasonCode.QUOTE_OUTSIDE_SPAN
            elif not _contains_amount(claim.quote, proposition):
                code = ReasonCode.QUOTE_WITHOUT_AMOUNT
            elif index not in consistent:
                code = ReasonCode.CONDITION_MISSING
            else:
                break
            notes.append(Reason(code=code, claim=index, proposition=position))
        else:
            reasons += notes
            reasons.append(Reason(code=ReasonCode.PROPOSITION_NOT_MET, proposition=position))
    return reasons


def _program_errors(
    answer: Answer, gold: GoldQuestion, facts: Mapping[str, VersionFacts]
) -> list[Reason]:
    errors: list[Reason] = []
    gold_versions = {p.version_id for p in gold.propositions}
    for index, claim in enumerate(answer.claims):
        for_date = {p.version_id for p in gold.propositions if p.on == claim.on}
        # A version outside gold may be unknown; its claim is already wrong.
        known = facts.get(claim.version_id)
        if known is None and claim.version_id in gold_versions:
            raise KeyError(f"no facts for gold version {claim.version_id}")
        if claim.version_id not in (for_date or gold_versions) or (
            known is not None and not known.in_force(claim.on)
        ):
            errors.append(Reason(code=ReasonCode.WRONG_VERSION, claim=index))
        elif code := _displaces_gold(claim, answer, gold):
            errors.append(Reason(code=code, claim=index))
        quote = normalise(claim.quote)
        if known is not None and (not quote or quote not in known.text):
            errors.append(Reason(code=ReasonCode.QUOTE_NOT_IN_VERSION, claim=index))
    return errors


def _displaces_gold(claim: Claim, answer: Answer, gold: GoldQuestion) -> ReasonCode | None:
    """The error of a claim that states another amount where the gold one is stated nowhere."""
    here = [p for p in gold.propositions if (p.on, p.version_id) == (claim.on, claim.version_id)]
    if not claim.value.strip() or any(_states(claim, p) for p in here):
        return None
    missing = [p for p in here if not any(_states(other, p) for other in answer.claims)]
    if not missing:
        return None
    stated = parse_quantity(claim.value, claim.unit)
    if stated is None:
        return ReasonCode.UNREADABLE_AMOUNT
    if any(stated.value == _gold_quantity(p).value for p in missing):
        return ReasonCode.WRONG_UNIT
    return ReasonCode.WRONG_QUANTITY


def _states(claim: Claim, proposition: GoldProposition) -> bool:
    stated = parse_quantity(claim.value, claim.unit)
    return (
        (claim.on, claim.version_id) == (proposition.on, proposition.version_id)
        and stated is not None
        and same_quantity(stated, _gold_quantity(proposition))
    )


def _gold_quantity(proposition: GoldProposition) -> Quantity:
    quantity = parse_quantity(proposition.value, proposition.unit)
    if quantity is None:
        raise ValueError(f"unreadable gold amount: {proposition.value!r} {proposition.unit}")
    return quantity


def _overlaps_span(quote: str, proposition: GoldProposition, text: str) -> bool:
    quote = normalise(quote)
    start = text.find(quote) if quote else -1
    first, last = proposition.span_start, proposition.span_end
    if last - first < _MIN_OVERLAP:
        # A short span is required whole, but not its final full stop and the like.
        span = text[first:last]
        first += len(span) - len(span.lstrip(_END_MARKS))
        last -= len(span) - len(span.rstrip(_END_MARKS))
    enough = min(_MIN_OVERLAP, last - first)
    while start >= 0:
        overlap = min(start + len(quote), last) - max(start, first)
        if overlap >= enough:
            return True
        start = text.find(quote, start + 1)
    return False


def _contains_amount(quote: str, proposition: GoldProposition) -> bool:
    wanted = _gold_quantity(proposition)
    return any(same_quantity(found, wanted) for found in find_quantities(normalise(quote)))
