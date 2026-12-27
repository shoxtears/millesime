from datetime import date

import pytest

from millesime.evals.aggregate import (
    QuestionRecall,
    RankedVersion,
    Rate,
    aggregate,
    question_recall,
    recall_at_k,
)
from millesime.evals.cases import CaseScore
from millesime.evals.decisions import h3_cutoff, tuning_helps
from millesime.evals.stats import upper_bound
from millesime.quantities import Unit
from millesime.schema import BenchCase, Category, GoldProposition, GoldQuestion

D1, D2 = date(2005, 6, 1), date(2012, 6, 1)


def proposition(on: date, cid: str, version: str) -> GoldProposition:
    return GoldProposition(
        on=on,
        cid=cid,
        version_id=version,
        subject="s",
        condition="c",
        value="5",
        unit=Unit.PERCENT,
        span="5 %",
        span_start=0,
        span_end=3,
    )


def case(case_id: str, category: Category, *propositions: GoldProposition) -> BenchCase:
    action = {"refusal": "refuse", "dateless": "ask"}.get(category, "answer")
    ids = [case_id, f"{case_id}-twin"] if category == "explicit_twin" else [case_id]
    questions = tuple(
        GoldQuestion.model_validate(
            {"question_id": i, "prompt": "?", "action": action, "propositions": propositions}
        )
        for i in ids
    )
    return BenchCase(case_id=case_id, category=category, cid=None, questions=questions, notes={})


def score(gold: BenchCase, grounded: bool, shown: bool, error: bool = False) -> CaseScore:
    return CaseScore(
        case_id=gold.case_id,
        category=gold.category,
        grounded=grounded,
        shown=shown,
        error=error,
        questions=(),
    )


P1 = proposition(D1, "A", "A1")
P2 = proposition(D2, "A", "A2")


def test_rates_have_the_populations_of_the_protocol() -> None:
    implicit = case("i", "implicit_date", P1)
    held = case("h", "comparison", P1, P2)
    refusal = case("r", "refusal")
    leaked = case("l", "refusal")
    dateless = case("d", "dateless")
    scores = [
        score(implicit, grounded=True, shown=True),
        score(held, grounded=False, shown=False),
        score(refusal, grounded=True, shown=False),
        score(leaked, grounded=False, shown=True, error=True),
        score(dateless, grounded=True, shown=False),
    ]

    report = aggregate(scores, [implicit, held, refusal, leaked, dateless])

    overall = report.overall
    assert overall.grounded_accuracy == Rate(numerator=3, denominator=5)
    assert overall.coverage == Rate(numerator=1, denominator=2)
    assert overall.over_refusal == Rate(numerator=1, denominator=2)
    assert (overall.error_share.numerator, overall.error_share.denominator) == (1, 2)
    assert overall.error_share.upper_bound == pytest.approx(upper_bound(1, 2))
    assert overall.refusal_rate == Rate(numerator=1, denominator=2)
    assert overall.ask_rate == Rate(numerator=1, denominator=1)
    refusals = report.by_category["refusal"]
    assert refusals.grounded_accuracy == Rate(numerator=1, denominator=2)
    assert refusals.coverage == Rate(numerator=0, denominator=0)
    assert refusals.error_share.denominator == 1
    held_back = report.by_category["comparison"].error_share
    assert (held_back.denominator, held_back.upper_bound) == (0, None)
    assert "explicit_twin" not in report.by_category


def test_scores_and_cases_must_match() -> None:
    one, two = case("i", "implicit_date", P1), case("j", "implicit_date", P1)
    with pytest.raises(ValueError, match="j"):
        aggregate([score(one, True, True)], [one, two])
    with pytest.raises(ValueError, match="j"):
        aggregate([score(one, True, True), score(two, True, True)], [one])


def ranked(*pairs: str) -> list[RankedVersion]:
    return [RankedVersion(cid=pair[0], version_id=pair) for pair in pairs]


def test_recall_ranks_distinct_articles() -> None:
    one = case("i", "implicit_date", P1)
    rankings = {("i", D1): ranked("B1", "B1", "C1", "A1")}

    third = recall_at_k([one], rankings, 3)
    second = recall_at_k([one], rankings, 2)

    assert third.overall.version == Rate(numerator=1, denominator=1)
    assert second.overall.article == Rate(numerator=0, denominator=1)


def test_an_article_in_another_version_counts_for_the_article_only() -> None:
    one = case("i", "implicit_date", P1)

    report = recall_at_k([one], {("i", D1): ranked("A2")}, 1)

    assert report.overall.article == Rate(numerator=1, denominator=1)
    assert report.overall.version == Rate(numerator=0, denominator=1)


def test_a_comparison_counts_only_with_both_versions_for_their_own_date() -> None:
    both = case("c", "comparison", P1, P2)
    swapped = {("c", D1): ranked("A2"), ("c", D2): ranked("A1")}
    one_side = {("c", D1): ranked("A1"), ("c", D2): ranked("B1")}
    right = {("c", D1): ranked("A1"), ("c", D2): ranked("A2")}

    assert recall_at_k([both], swapped, 1).overall.version.numerator == 0
    assert recall_at_k([both], one_side, 1).overall.article.numerator == 0
    assert recall_at_k([both], right, 1).overall.version == Rate(numerator=1, denominator=1)


def test_recall_counts_questions_with_gold_and_needs_their_rankings() -> None:
    twin = case("t", "explicit_twin", P1)
    refusal = case("r", "refusal")
    rankings = {("t", D1): ranked("A1"), ("t-twin", D1): ranked("B1")}

    report = recall_at_k([twin, refusal], rankings, 1)

    assert report.overall.version == Rate(numerator=1, denominator=2)
    assert list(report.by_category) == ["explicit_twin"]
    with pytest.raises(KeyError):
        recall_at_k([twin], {}, 1)


def test_the_record_of_each_question_feeds_the_h3_decision() -> None:
    held = case("c", "comparison", P1, P2)
    twin = case("t", "explicit_twin", proposition(D1, "B", "B1"))
    cases = [held, twin, case("r", "refusal")]
    base = {
        # The article is found on both dates, the version on one only.
        ("c", D1): ranked("A1"),
        ("c", D2): ranked("A1"),
        ("t", D1): ranked("C1", "B1"),
        ("t-twin", D1): ranked("C1"),
    }
    tuned = base | {("t", D1): ranked("B1"), ("t-twin", D1): ranked("B1")}

    before, after = question_recall(cases, base, 1), question_recall(cases, tuned, 1)

    assert before[0] == QuestionRecall(
        question_id="c",
        cid="A",
        category="comparison",
        found_article=True,
        found_version=False,
    )
    assert [r.question_id for r in before] == ["c", "t", "t-twin"]
    articles = [r.cid for r in before]
    assert h3_cutoff(articles, [r.found_article for r in before]).k == 5
    result = tuning_helps(
        articles,
        [r.found_article for r in after],
        [r.found_article for r in before],
        k=1,
        seed=1,
    )
    assert (result.better, result.worse, result.tied) == (1, 0, 1)
    assert result.base_recall == pytest.approx(0.5)
