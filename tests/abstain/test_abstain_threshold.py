import pytest
from abstain_fakes import features

from millesime.abstain.gate import Gate
from millesime.abstain.threshold import choose_threshold, curve
from millesime.evals.stats import upper_bound


def identity() -> Gate:
    """A gate whose score rises with the reranker score."""
    return Gate(
        system="single_pass",
        features=("top_score",),
        means=(0.0,),
        scales=(1.0,),
        weights=(-1.0,),
        intercept=0.0,
        threshold=1.0,
        version="test",
    )


def row(score: float, error: bool, case: str, **kwargs):
    return features(score, **kwargs), error, case


def at(score: float) -> float:
    return identity().score(features(score))


def test_takes_the_highest_coverage_within_two_percent():
    rows = [row(1 - i / 1000, i == 60, f"c{i}") for i in range(100)]

    # One error among 100 shown is 1%, so everything may be shown.
    assert choose_threshold(identity(), rows).threshold == at(rows[99][0].top_score)


def test_stops_before_the_errors_that_break_the_bar():
    rows = [row(1 - i / 1000, i >= 50, f"c{i}") for i in range(100)]

    # 50 right, then one error is 1 of 51 (1.96%), a second one 2 of 52.
    assert choose_threshold(identity(), rows).threshold == at(rows[50][0].top_score)


def test_equal_coverage_goes_to_the_stricter_threshold():
    rows = [row(0.9, False, "c1"), row(0.8, False, "c2"), row(0.3, False, "c2")]

    assert choose_threshold(identity(), rows).threshold == at(0.8)


def test_coverage_counts_answerable_cases_only():
    # Showing the refusal case adds no coverage, so the stricter threshold wins.
    rows = [row(0.9 - i / 1000, False, f"c{i}") for i in range(99)] + [row(0.1, True, "no")]
    answerable = {f"c{i}" for i in range(99)}

    assert choose_threshold(identity(), rows, answerable=answerable).threshold == at(
        rows[98][0].top_score
    )


def test_none_below_two_percent_keeps_the_strictest_threshold_that_shows_one():
    rows = [row(0.9, True, "c1"), row(0.5, False, "c2"), row(0.99, False, "v", violations=1)]

    assert choose_threshold(identity(), rows).threshold == at(0.9)


def test_without_errors_everything_without_a_violation_is_shown():
    rows = [row(0.9, False, "c1"), row(0.2, False, "c2"), row(0.1, True, "v", violations=1)]

    assert choose_threshold(identity(), rows).threshold == at(0.2)


def test_a_case_with_two_questions_is_one_unit_and_an_error_if_either_is():
    rows = [row(0.9, False, "twin"), row(0.8, True, "twin"), row(0.7, False, "c2")]

    points = curve(identity(), rows)

    assert [(p.shown, p.errors) for p in points] == [(1, 0), (1, 1), (2, 1)]
    assert [p.coverage for p in points] == [0.5, 0.5, 1.0]
    assert points[1].upper_bound == upper_bound(1, 1)
    assert points[2].error_share == 0.5


def test_nothing_shown_cannot_be_calibrated():
    with pytest.raises(ValueError, match="no shown"):
        choose_threshold(identity(), [row(0.9, False, "v", violations=1)])
