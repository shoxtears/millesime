from datetime import date

import pytest
from pydantic import ValidationError

from millesime.evals.cases import (
    ClaimJudgement,
    Condition,
    JudgementMissing,
    Period,
    Reason,
    ReasonCode,
    VersionFacts,
    claims_to_judge,
    score_case,
    score_question,
)
from millesime.quantities import Unit
from millesime.schema import Answer, BenchCase, Claim, GoldProposition, GoldQuestion

D1, D2 = date(2005, 6, 1), date(2012, 6, 1)
OLD = "Pour les revenus agricoles, le seuil est fixé à 100.000 F pour les foyers imposables."
NEW = "Pour les revenus agricoles, le seuil est fixé à 33 1/3 % des recettes du foyer."
TEXTS = {"V1": OLD, "V2": NEW, "V0": "Le seuil est fixé à 100.000 F dans la version abrogée."}
PERIODS = {
    "V0": Period(valid_from=date(1990, 1, 1), valid_to=date(2000, 1, 1)),
    "V1": Period(valid_from=date(2000, 1, 1), valid_to=date(2010, 1, 1)),
    "V2": Period(valid_from=date(2010, 1, 1), valid_to=None),
}
FACTS = {name: VersionFacts(text=TEXTS[name], periods=(PERIODS[name],)) for name in TEXTS}


def span_of(text: str, span: str) -> tuple[int, int]:
    start = text.index(span)
    return start, start + len(span)


def proposition(on: date, version: str, value: str, unit: Unit, span: str) -> GoldProposition:
    start, end = span_of(TEXTS[version], span)
    return GoldProposition(
        on=on,
        cid="C1",
        version_id=version,
        subject="seuil",
        condition="revenus agricoles",
        value=value,
        unit=unit,
        span=span,
        span_start=start,
        span_end=end,
    )


P1 = proposition(D1, "V1", "100.000", Unit.FRF, "le seuil est fixé à 100.000 F")
P2 = proposition(D2, "V2", "33 1/3", Unit.PERCENT, "le seuil est fixé à 33 1/3 %")


def gold(*propositions: GoldProposition, question_id: str = "q1") -> GoldQuestion:
    return GoldQuestion(
        question_id=question_id, prompt="?", action="answer", propositions=propositions
    )


def claim(
    on: date = D1,
    version: str = "V1",
    value: str = "100 000",
    unit: str = "F",
    quote: str = "le seuil est fixé à 100.000 F",
) -> Claim:
    return Claim(
        on=on,
        version_id=version,
        subject="seuil",
        condition="revenus agricoles",
        value=value,
        unit=unit,
        quote=quote,
    )


GOOD1 = claim()
GOOD2 = claim(D2, "V2", "33,33", "%", "le seuil est fixé à 33 1/3 %")


def answer(*claims: Claim) -> Answer:
    return Answer(action="answer", claims=claims)


def ok(index: int, condition: Condition = "consistent", supported: bool = True) -> ClaimJudgement:
    return ClaimJudgement(claim_index=index, condition=condition, supported=supported)


def codes(reasons: tuple[Reason, ...]) -> set[ReasonCode]:
    return {reason.code for reason in reasons}


def test_correct_answer_with_the_number_written_differently_is_grounded() -> None:
    score = score_question(answer(GOOD1), gold(P1), FACTS, [ok(0)])
    assert (score.grounded, score.shown, score.error, score.reasons) == (True, True, False, ())


def test_quote_may_differ_in_spacing() -> None:
    spaced = claim(quote="le seuil est fixé\u00a0à 100.000\u202fF")
    assert score_question(answer(spaced), gold(P1), FACTS, [ok(0)]).grounded


def test_reversed_condition_is_an_error() -> None:
    score = score_question(answer(GOOD1), gold(P1), FACTS, [ok(0, "contradicts")])
    assert score.error
    assert not score.grounded
    assert ReasonCode.CONDITION_CONTRADICTS in codes(score.reasons)


def test_missing_condition_is_neither_grounded_nor_an_error() -> None:
    score = score_question(answer(GOOD1), gold(P1), FACTS, [ok(0, "missing")])
    assert (score.grounded, score.error) == (False, False)
    assert ReasonCode.CONDITION_MISSING in codes(score.reasons)


@pytest.mark.parametrize(
    ("bad", "code"),
    [
        (claim(unit="EUR"), ReasonCode.WRONG_UNIT),
        (claim(value="200 000"), ReasonCode.WRONG_QUANTITY),
        (claim(value="environ cent mille"), ReasonCode.UNREADABLE_AMOUNT),
        (claim(unit="kg"), ReasonCode.UNREADABLE_AMOUNT),
        (claim(version="V0"), ReasonCode.WRONG_VERSION),
        (claim(quote="le seuil est fixé à 33 1/3 %"), ReasonCode.QUOTE_NOT_IN_VERSION),
        (claim(quote=""), ReasonCode.QUOTE_NOT_IN_VERSION),
    ],
)
def test_contradicting_gold_is_an_error_without_a_judge(bad: Claim, code: ReasonCode) -> None:
    assert claims_to_judge(answer(bad), gold(P1), FACTS) == []
    score = score_question(answer(bad), gold(P1), FACTS, [])
    assert score.error
    assert not score.grounded
    assert code in codes(score.reasons)


def test_extra_unsupported_claim_is_an_error() -> None:
    extra = claim(value="500", quote="pour les foyers imposables")
    items = claims_to_judge(answer(GOOD1, extra), gold(P1), FACTS)
    assert [item.claim_index for item in items] == [0, 1]
    assert items[1].version_text == OLD
    assert items[1].propositions == (P1,)
    score = score_question(answer(GOOD1, extra), gold(P1), FACTS, [ok(0), ok(1, supported=False)])
    assert score.error
    assert not score.grounded
    assert ReasonCode.UNSUPPORTED in codes(score.reasons)


def test_extra_supported_claim_keeps_the_answer_grounded() -> None:
    extra = claim(value="500", quote="pour les foyers imposables")
    score = score_question(answer(GOOD1, extra), gold(P1), FACTS, [ok(0), ok(1)])
    assert (score.grounded, score.error) == (True, False)


def test_claim_without_an_amount_goes_to_the_judge() -> None:
    vague = claim(value="", unit="")
    score = score_question(answer(vague), gold(P1), FACTS, [ok(0)])
    assert (score.grounded, score.error) == (False, False)


def test_quote_outside_the_supporting_span_is_not_grounded() -> None:
    elsewhere = claim(quote="pour les foyers imposables")
    score = score_question(answer(elsewhere), gold(P1), FACTS, [ok(0)])
    assert (score.grounded, score.error) == (False, False)
    assert ReasonCode.QUOTE_OUTSIDE_SPAN in codes(score.reasons)


@pytest.mark.parametrize(
    ("quote", "grounded"),
    [
        ("est fixé à 100.000 F", True),  # exactly 20 characters inside the span
        ("fixé à 100.000 F", False),  # inside the span, but only 16 characters
        (OLD, True),  # covers the whole span
        ("à 100.000 F pour les foyers", False),  # 11 shared characters of both
        ("est fixé à 100.000 F pour les foyers", True),  # 20 shared characters
    ],
)
def test_quote_must_overlap_the_span(quote: str, grounded: bool) -> None:
    score = score_question(answer(claim(quote=quote)), gold(P1), FACTS, [ok(0)])
    assert score.grounded is grounded


def test_one_sided_comparison_is_neither_grounded_nor_an_error() -> None:
    score = score_question(answer(GOOD1), gold(P1, P2), FACTS, [ok(0)])
    assert (score.grounded, score.shown, score.error) == (False, True, False)
    assert ReasonCode.PROPOSITION_NOT_MET in codes(score.reasons)
    assert score_question(answer(GOOD1, GOOD2), gold(P1, P2), FACTS, [ok(0), ok(1)]).grounded


def test_gold_version_cited_for_the_other_date_is_an_error() -> None:
    swapped = claim(D2, "V1")
    score = score_question(answer(GOOD1, swapped), gold(P1, P2), FACTS, [ok(0)])
    assert score.error
    assert ReasonCode.WRONG_VERSION in codes(score.reasons)


@pytest.mark.parametrize("expected", ["refuse", "ask"])
def test_answering_a_refusal_or_dateless_question_is_an_error(expected: str) -> None:
    question = GoldQuestion.model_validate(
        {"question_id": "q1", "prompt": "?", "action": expected, "propositions": ()}
    )
    answered = score_question(answer(GOOD1), question, FACTS, [])
    assert (answered.grounded, answered.shown, answered.error) == (False, True, True)
    held = score_question(Answer.model_validate({"action": expected}), question, FACTS, [])
    assert (held.grounded, held.shown, held.error) == (True, False, False)


def test_refusing_an_answerable_question_is_not_an_error() -> None:
    score = score_question(Answer(action="refuse"), gold(P1), FACTS, [])
    assert (score.grounded, score.shown, score.error) == (False, False, False)


def test_no_answer_at_all_is_not_grounded_even_on_a_refusal_question() -> None:
    question = GoldQuestion(question_id="q1", prompt="?", action="refuse", propositions=())
    score = score_question(None, question, FACTS, [])
    assert (score.grounded, score.shown, score.error) == (False, False, False)


def test_missing_judgement_raises() -> None:
    with pytest.raises(JudgementMissing):
        score_question(answer(GOOD1), gold(P1), FACTS, [])


def test_twin_with_one_side_wrong_is_an_error_of_the_case() -> None:
    case = BenchCase(
        case_id="c1",
        category="explicit_twin",
        cid="C1",
        questions=(gold(P1, question_id="a"), gold(P2, question_id="b")),
        notes={},
    )
    wrong = claim(D2, "V2", "50", "%", "le seuil est fixé à 33 1/3 %")
    score = score_case(
        {"a": answer(GOOD1), "b": answer(wrong)}, case, FACTS, {"a": [ok(0)], "b": []}
    )
    assert (score.grounded, score.shown, score.error) == (False, True, True)
    assert [q.grounded for q in score.questions] == [True, False]
    right = score_case(
        {"a": answer(GOOD1), "b": answer(GOOD2)}, case, FACTS, {"a": [ok(0)], "b": [ok(0)]}
    )
    assert (right.grounded, right.error) == (True, False)


def test_answer_and_case_shapes_are_checked() -> None:
    with pytest.raises(ValidationError):
        Answer(action="answer")
    with pytest.raises(ValidationError):
        Answer(action="refuse", claims=(GOOD1,))
    with pytest.raises(ValidationError):
        BenchCase(case_id="c", category="explicit_twin", cid=None, questions=(gold(P1),), notes={})
    with pytest.raises(ValidationError):
        BenchCase(case_id="c", category="comparison", cid=None, questions=(gold(P1),), notes={})
    with pytest.raises(ValidationError):
        GoldQuestion(question_id="q", prompt="?", action="answer", propositions=())


def test_quote_without_the_amount_is_not_grounded_and_not_an_error() -> None:
    silent = claim(quote="le seuil est fixé à 100")
    score = score_question(answer(silent), gold(P1), FACTS, [ok(0)])
    assert (score.grounded, score.error) == (False, False)
    assert ReasonCode.QUOTE_WITHOUT_AMOUNT in codes(score.reasons)


def test_a_span_shorter_than_the_minimum_needs_to_be_covered_whole() -> None:
    short = proposition(D1, "V1", "100.000", Unit.FRF, "100.000 F")
    assert score_question(answer(GOOD1), gold(short), FACTS, [ok(0)]).grounded


LINE = "véhicules de plus de vingt ans d'âge : 1.100 F."


@pytest.mark.parametrize(
    ("span", "quote", "grounded"),
    [
        ("1.100 F.", LINE.removesuffix("."), True),  # all but the final full stop
        ("1.100 F.", LINE, True),
        (": 1.100 F.", "1.100 F", True),  # punctuation and space at both ends
        ("1.100 F.", "100 F.", False),  # a digit of the span is missing
        ("1.100 F.", "1.100", False),  # the unit is part of the span
        (LINE, "d'âge : 1.100 F.", False),  # a long span still needs 20 characters
    ],
)
def test_punctuation_at_the_ends_of_a_short_span_need_not_be_quoted(
    span: str, quote: str, grounded: bool
) -> None:
    facts = {"V1": VersionFacts(text=LINE, periods=(PERIODS["V1"],))}
    start, end = span_of(LINE, span)
    short = proposition(D1, "V1", "100.000", Unit.FRF, "100.000 F").model_copy(
        update={"value": "1.100", "span": span, "span_start": start, "span_end": end}
    )
    score = score_question(answer(claim(value="1100", quote=quote)), gold(short), facts, [ok(0)])
    assert score.grounded is grounded


@pytest.mark.parametrize("on", [date(1999, 12, 31), date(2010, 1, 1)])
def test_a_version_not_in_force_on_a_date_outside_gold_is_wrong_without_a_judge(on: date) -> None:
    stray = claim(on)
    score = score_question(answer(GOOD1, stray), gold(P1), FACTS, [ok(0)])
    assert score.error
    assert ReasonCode.WRONG_VERSION in codes(score.reasons)


def test_a_version_in_force_on_a_date_outside_gold_goes_to_the_judge() -> None:
    other_day = claim(date(2000, 1, 1))
    items = claims_to_judge(answer(GOOD1, other_day), gold(P1), FACTS)
    assert [item.claim_index for item in items] == [0, 1]
