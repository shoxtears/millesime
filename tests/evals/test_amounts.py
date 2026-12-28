from dataclasses import dataclass
from datetime import date
from decimal import Decimal

import pytest

from millesime.evals.amounts import (
    Measured,
    Refusal,
    by_category,
    by_validity,
    counts,
    difference,
    measure,
    measured,
    paired_table,
    refusals,
    still_in_force,
)
from millesime.quantities import Unit
from millesime.schema import Answer, BenchCase, Claim, GoldProposition, GoldQuestion
from millesime.store.query import ArticleVersion


def proposition(value: str, on: date, version_id: str, unit: Unit = Unit.PERCENT):
    return GoldProposition(
        on=on,
        cid="CID",
        version_id=version_id,
        subject="taux",
        condition="du sol",
        value=value,
        unit=unit,
        span=value,
        span_start=0,
        span_end=len(value),
    )


OLD = proposition("12", date(2009, 3, 1), "OLD")
NEW = proposition("15", date(2020, 3, 1), "NEW")


def said(*amounts: tuple[str, str]) -> Answer:
    """Claims of another version, date, quote and condition than the gold ones."""
    return Answer(
        action="answer",
        claims=tuple(
            Claim(
                on=date(2026, 8, 5),
                version_id="OTHER",
                subject="x",
                condition="y",
                value=value,
                unit=unit,
                quote="z",
            )
            for value, unit in amounts
        ),
    )


REFUSAL = Answer(action="refuse", reason="non")


def test_the_amount_alone_makes_an_answer_right():
    assert measure(said(("12", "%")), [OLD]) == "right"
    assert measure(said(("12,00 %", "%")), [OLD]) == "right"
    assert measure(said(("15", "%"), ("12", "%")), [OLD]) == "right"


def test_another_amount_or_unit_is_wrong():
    assert measure(said(("15", "%")), [OLD]) == "wrong"
    assert measure(said(("12", "€")), [OLD]) == "wrong"


def test_one_of_two_comparison_amounts_is_wrong():
    assert measure(said(("15", "%")), [OLD, NEW]) == "wrong"
    assert measure(said(("15", "%"), ("12", "%")), [OLD, NEW]) == "right"


@pytest.mark.parametrize("answer", [None, REFUSAL, Answer(action="ask", reason="quand ?")])
def test_what_shows_nothing_is_none(answer):
    assert measure(answer, [OLD]) == "none"
    assert measure(answer, []) == "not_shown"


def test_an_answer_to_a_question_without_gold_amount_is_shown():
    assert measure(said(("12", "%")), []) == "shown"


@dataclass
class Stored:
    answer: Answer | None


@dataclass
class Item:
    case_id: str
    outcomes: dict[str, Stored]


def question(question_id: str, *propositions: GoldProposition) -> GoldQuestion:
    return GoldQuestion(
        question_id=question_id,
        prompt="?",
        action="answer" if propositions else "refuse",
        propositions=propositions,
    )


CASES = [
    BenchCase(
        case_id="twin",
        category="explicit_twin",
        cid="CID",
        questions=(question("t-old", OLD), question("t-new", NEW)),
        notes={},
    ),
    BenchCase(
        case_id="compare",
        category="comparison",
        cid="CID",
        # The later of the two amounts counts for the split by validity, whatever the order.
        questions=(question("c", NEW, OLD),),
        notes={},
    ),
    BenchCase(
        case_id="refusal",
        category="refusal",
        cid=None,
        questions=(question("r"),),
        notes={},
    ),
]


def items(t_old: Answer, t_new: Answer, compare: Answer, refusal: Answer) -> list[Item]:
    return [
        Item("twin", {"t-old": Stored(t_old), "t-new": Stored(t_new)}),
        Item("compare", {"c": Stored(compare)}),
        Item("refusal", {"r": Stored(refusal)}),
    ]


ORDINARY = items(said(("15", "%")), said(("15", "%")), said(("15", "%")), said(("1", "%")))
OURS = items(said(("12", "%")), REFUSAL, said(("15", "%"), ("12", "%")), REFUSAL)


def rows(run: list[Item]) -> list[Measured]:
    return measured(run, CASES, current={"NEW"})


def test_counts_overall_by_category_and_by_validity_of_the_gold_version():
    ordinary = rows(ORDINARY)

    assert counts(ordinary) == {"right": 1, "wrong": 2, "shown": 1}
    assert by_category(ordinary) == {
        "comparison": {"wrong": 1},
        "explicit_twin": {"right": 1, "wrong": 1},
        "refusal": {"shown": 1},
    }
    # A comparison has two dates and a refusal question no gold version: neither is counted.
    assert by_validity(ordinary) == {"in_force": {"right": 1}, "replaced": {"wrong": 1}}


def test_the_versions_in_force_are_read_from_the_corpus():
    newest = ArticleVersion(
        cid="CID",
        version_id="NEW",
        code_id="CGI",
        num="1",
        version_no=Decimal(1),
        status="VIGUEUR",
        section_path="",
        body_html="",
        body_text="",
        nota="",
        valid_from=date(2015, 1, 1),
        valid_to=None,
    )

    class Corpus:
        def version(self, version_id: str) -> ArticleVersion | None:
            return None

        def in_force(self, cid: str, on: date) -> ArticleVersion | None:
            assert (cid, on) == ("CID", date(2026, 8, 5))
            return newest

    assert still_in_force(CASES, Corpus(), date(2026, 8, 5)) == {"NEW"}


def test_the_paired_table_counts_questions_by_both_measures():
    assert paired_table(rows(ORDINARY), rows(OURS)) == {
        ("wrong", "right"): 2,
        ("right", "none"): 1,
        ("shown", "not_shown"): 1,
    }


def test_the_paired_difference_is_over_the_questions_with_a_gold_amount():
    right = difference(rows(ORDINARY), rows(OURS), "right", seed=1)
    wrong = difference(rows(ORDINARY), rows(OURS), "wrong", seed=1)

    assert right.estimate == pytest.approx(-1 / 3)
    assert wrong.estimate == pytest.approx(2 / 3)
    low, high = right.interval(0.95)
    assert low <= right.estimate <= high
    assert len(right.samples) == 10_000
    assert (difference(rows(ORDINARY), rows(OURS), "right", seed=1).samples == right.samples).all()


def test_a_twin_is_resampled_as_one_case():
    twin = [row for row in rows(ORDINARY) if row.case_id == "twin"]
    other = [row for row in rows(OURS) if row.case_id == "twin"]

    gain = difference(twin, other, "wrong", seed=1)

    # One question of the two differs; with the pair drawn as one, no resample can move.
    assert set(gain.samples.tolist()) == {0.5}


def test_runs_over_different_questions_are_not_paired():
    with pytest.raises(ValueError, match="same questions"):
        paired_table(rows(ORDINARY), rows(OURS)[1:])
    with pytest.raises(ValueError, match="same questions"):
        difference(rows(ORDINARY)[1:], rows(OURS), "right", seed=1)


def test_an_item_that_does_not_fit_the_gold_is_refused():
    with pytest.raises(ValueError, match="nowhere"):
        rows([Item("nowhere", {})])
    with pytest.raises(ValueError, match="twin"):
        rows([Item("twin", {"t-old": Stored(REFUSAL)})])


def test_the_amounts_a_refusal_names_are_counted():
    def refused(reason: str) -> Answer:
        return Answer(action="refuse", reason=reason)

    run = items(
        refused("Le taux de 12 % figure ailleurs."),
        refused("Un autre taux est de 20 %."),
        refused("Un délai de 15 ans."),
        refused("Un taux de 12 %."),
    )

    # The refusal question has no gold amount; a duration is not in the unit of a rate.
    assert refusals(run, CASES) == [
        Refusal(True, True),
        Refusal(True, False),
        Refusal(False, False),
    ]
