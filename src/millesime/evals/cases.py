"""Scoring of Millésime-Bench answers against gold, as the evaluation protocol defines it.

A program decides amount, unit, date, version and quote. Whether a condition agrees with gold
and whether the text supports a claim is left to a judge: `claims_to_judge` says which claims,
and scoring takes the verdicts.
"""

from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel

from millesime.quantities import Quantity, normalise, parse_quantity, same_quantity
from millesime.schema import Answer, BenchCase, Category, Claim, GoldProposition, GoldQuestion

Condition = Literal["consistent", "missing", "contradicts"]
_MIN_OVERLAP = 20


class ReasonCode(StrEnum):
    NO_ANSWER = "no_answer"
    WRONG_ACTION = "wrong_action"
    WRONG_VERSION = "wrong_version"
    WRONG_QUANTITY = "wrong_quantity"
    WRONG_UNIT = "wrong_unit"
    QUOTE_NOT_IN_VERSION = "quote_not_in_version"
    QUOTE_OUTSIDE_SPAN = "quote_outside_span"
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
        ReasonCode.QUOTE_NOT_IN_VERSION,
        ReasonCode.CONDITION_CONTRADICTS,
        ReasonCode.UNSUPPORTED,
    }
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
    answer: Answer, gold: GoldQuestion, texts: Mapping[str, str]
) -> list[JudgeItem]:
    """The claims the program cannot settle: all those without a program-decided error."""
    if gold.action != "answer" or answer.action != "answer":
        return []
    failed = {reason.claim for reason in _program_errors(answer, gold, texts)}
    return [
        JudgeItem(
            question_id=gold.question_id,
            claim_index=index,
            claim=claim,
            propositions=tuple(p for p in gold.propositions if p.version_id == claim.version_id),
            version_text=texts[claim.version_id],
        )
        for index, claim in enumerate(answer.claims)
        if index not in failed
    ]


def score_question(
    answer: Answer | None,
    gold: GoldQuestion,
    texts: Mapping[str, str],
    judgements: Sequence[ClaimJudgement],
) -> QuestionScore:
    """`answer` is None when the system produced nothing usable: not shown, never grounded."""
    shown = answer is not None and answer.action == "answer"
    if answer is None:
        reasons, error = [Reason(code=ReasonCode.NO_ANSWER)], False
    elif answer.action != gold.action:
        reasons, error = [Reason(code=ReasonCode.WRONG_ACTION)], shown
    elif shown:
        reasons = _check_claims(answer, gold, texts, judgements)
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
    texts: Mapping[str, str],
    judgements: Mapping[str, Sequence[ClaimJudgement]],
) -> CaseScore:
    """`answers` and `judgements` are keyed by question id."""
    questions = tuple(
        score_question(answers[gold.question_id], gold, texts, judgements.get(gold.question_id, ()))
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
    texts: Mapping[str, str],
    judgements: Sequence[ClaimJudgement],
) -> list[Reason]:
    reasons = _program_errors(answer, gold, texts)
    verdicts = {judgement.claim_index: judgement for judgement in judgements}
    consistent: set[int] = set()
    for item in claims_to_judge(answer, gold, texts):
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
            if not _overlaps_span(claim.quote, proposition, texts[proposition.version_id]):
                code = ReasonCode.QUOTE_OUTSIDE_SPAN
            elif index not in consistent:
                code = ReasonCode.CONDITION_MISSING
            else:
                break
            notes.append(Reason(code=code, claim=index, proposition=position))
        else:
            reasons += notes
            reasons.append(Reason(code=ReasonCode.PROPOSITION_NOT_MET, proposition=position))
    return reasons


def _program_errors(answer: Answer, gold: GoldQuestion, texts: Mapping[str, str]) -> list[Reason]:
    errors: list[Reason] = []
    gold_versions = {p.version_id for p in gold.propositions}
    for index, claim in enumerate(answer.claims):
        for_date = {p.version_id for p in gold.propositions if p.on == claim.on}
        if claim.version_id not in (for_date or gold_versions):
            errors.append(Reason(code=ReasonCode.WRONG_VERSION, claim=index))
        elif code := _displaces_gold(claim, answer, gold):
            errors.append(Reason(code=code, claim=index))
        # The text of a version outside gold may be unknown; its claim is already wrong.
        if (text := texts.get(claim.version_id)) is None:
            if claim.version_id in gold_versions:
                raise KeyError(f"no text for gold version {claim.version_id}")
        elif not (quote := normalise(claim.quote)) or quote not in text:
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
    if stated and any(stated.value == _gold_quantity(p).value for p in missing):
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
    span_length = proposition.span_end - proposition.span_start
    enough = min(_MIN_OVERLAP, span_length, len(quote))
    while start >= 0:
        overlap = min(start + len(quote), proposition.span_end) - max(start, proposition.span_start)
        if overlap >= enough:
            return True
        start = text.find(quote, start + 1)
    return False
