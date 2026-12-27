from collections.abc import Sequence

import numpy as np
import pytest

from millesime.evals.decisions import (
    agent_worth_its_cost,
    h3_cutoff,
    power_h4,
    safe_to_show,
    tuning_helps,
)

SEED = 7


def paired(better: int, worse: int, same: int) -> tuple[list[bool], list[bool]]:
    """Outcomes of the new system and of the one it is compared with."""
    new = [True] * better + [False] * worse + [True] * same
    old = [False] * better + [True] * worse + [True] * same
    return new, old


def h2(better: int, worse: int, same: int, agent_cost: float = 3.0):
    agent, single = paired(better, worse, same)
    cases = len(agent)
    return agent_worth_its_cost(agent, single, [agent_cost] * cases, [1.0] * cases, seed=SEED)


def h3(better: int, worse: int, same: int):
    tuned, base = paired(better, worse, same)
    return tuning_helps([f"a{i}" for i in range(len(tuned))], tuned, base, k=5, seed=SEED)


@pytest.mark.parametrize("rule", [h2, h3])
def test_three_better_and_none_worse_is_not_yet_a_gain(rule) -> None:
    result = rule(3, 0, 30)

    assert result.lower > 0
    assert result.p_value == pytest.approx(0.125)
    assert result.verdict == "insufficient_evidence"


@pytest.mark.parametrize("rule", [h2, h3])
def test_a_clear_gain_is_supported_and_a_clear_loss_is_not(rule) -> None:
    gain, loss = rule(20, 2, 30), rule(0, 12, 30)

    assert (gain.verdict, loss.verdict) == ("supported", "not_supported")
    assert gain.lower > 0
    assert gain.p_value < 0.05
    assert loss.upper <= 0


@pytest.mark.parametrize("rule", [h2, h3])
def test_no_discordant_unit_shows_nothing(rule) -> None:
    result = rule(0, 0, 33)

    assert (result.difference, result.lower, result.upper, result.p_value) == (0, 0, 0, 1)
    assert result.verdict == "insufficient_evidence"
    assert "same result on every" in result.reason


def test_a_cost_above_the_bar_comes_before_identical_results() -> None:
    assert h2(0, 0, 33, agent_cost=4.1).verdict == "not_supported"


@pytest.mark.parametrize(
    ("found", "missed", "k"),
    [(9, 1, 5), (91, 9, 1), (8, 2, 5), (10, 0, 1)],
)
def test_h3_is_measured_at_5_unless_recall_there_is_above_90_percent(
    found: int, missed: int, k: int
) -> None:
    articles = [f"a{i}" for i in range(found + missed)]

    cutoff = h3_cutoff(articles, [True] * found + [False] * missed)

    assert (cutoff.k, cutoff.articles, cutoff.questions) == (k, found + missed, found + missed)


def test_h3_cutoff_is_exact_where_floats_are_not() -> None:
    # Seven articles at exactly 0.9: a float mean can come out above 0.9.
    articles = [f"a{i}" for i in range(7) for _ in range(10)]
    found = ([True] * 9 + [False]) * 7

    assert h3_cutoff(articles, found).k == 5


def test_h3_cutoff_weighs_articles_equally() -> None:
    # 10 of 11 questions are found, but one of the two articles is not found at all.
    cutoff = h3_cutoff(["big"] * 10 + ["small"], [True] * 10 + [False])

    assert (cutoff.k, cutoff.recall_at_5, cutoff.articles, cutoff.questions) == (5, 0.5, 2, 11)


def test_a_gain_at_too_high_a_cost_is_not_supported() -> None:
    assert h2(20, 2, 30, agent_cost=4.0).verdict == "supported"
    costly = h2(20, 2, 30, agent_cost=4.1)

    assert costly.verdict == "not_supported"
    assert costly.cost_ratio == pytest.approx(4.1)


@pytest.mark.parametrize(
    ("better", "worse", "gain"),
    [(20, 2, "gain is shown"), (3, 0, "no gain is shown"), (0, 12, "no gain is shown")],
)
def test_a_cost_above_the_bar_is_a_miss_whatever_the_gain(
    better: int, worse: int, gain: str
) -> None:
    result = h2(better, worse, 30, agent_cost=4.1)

    assert result.verdict == "not_supported"
    assert "cost" in result.reason
    assert gain in result.reason.lower()


def test_h3_weighs_articles_equally_and_signs_their_mean_difference() -> None:
    # One article with four questions lost, three articles with one question gained.
    articles = ["big"] * 4 + ["a", "b", "c"]
    tuned = [False] * 4 + [True] * 3
    base = [True] * 4 + [False] * 3

    result = tuning_helps(articles, tuned, base, k=1, seed=SEED)

    assert result.k == 1
    assert (result.questions, result.articles) == (7, 4)
    assert (result.better, result.worse, result.tied) == (3, 1, 0)
    assert result.difference == pytest.approx(0.5)


def test_mismatched_or_empty_input_is_refused() -> None:
    with pytest.raises(ValueError, match="length"):
        tuning_helps(["a"], [True, False], [True], k=5, seed=SEED)
    with pytest.raises(ValueError, match="length"):
        agent_worth_its_cost([True], [True], [1.0], [], seed=SEED)
    with pytest.raises(ValueError, match="empty"):
        agent_worth_its_cost([], [], [], [], seed=SEED)


def without_effect(units: int, seed: int) -> tuple[list[bool], list[bool]]:
    """Few units differ and each goes either way with the same probability."""
    rng = np.random.default_rng(seed)
    discordant = int(rng.integers(3, 6))
    better = int(rng.binomial(discordant, 0.5))
    return paired(better, discordant - better, units - discordant)


@pytest.mark.parametrize("rule", ["h2", "h3"])
def test_without_an_effect_the_rule_rarely_passes_where_the_bootstrap_alone_does(rule) -> None:
    runs = 1000
    passed: Sequence[bool] = []
    bootstrap_alone: Sequence[bool] = []
    for run in range(runs):
        new, old = without_effect(33, run)
        if rule == "h2":
            result = agent_worth_its_cost(new, old, [1.0] * 33, [1.0] * 33, seed=run)
        else:
            result = tuning_helps([f"a{i}" for i in range(33)], new, old, k=5, seed=run)
        passed.append(result.verdict == "supported")
        bootstrap_alone.append(result.lower > 0)

    assert sum(passed) / runs <= 0.05
    assert sum(bootstrap_alone) / runs > 0.05


@pytest.mark.parametrize(
    ("errors", "shown", "verdict"),
    [
        (6, 250, "supported"),
        (7, 250, "insufficient_evidence"),
        (12, 250, "insufficient_evidence"),  # 4.8% observed
        (13, 250, "not_supported"),
        (8, 300, "supported"),
        (9, 300, "insufficient_evidence"),
        (0, 0, "insufficient_evidence"),
    ],
)
def test_h4_needs_the_bound_and_not_only_the_share(errors: int, shown: int, verdict: str) -> None:
    result = safe_to_show(errors, shown)

    assert result.verdict == verdict
    assert (result.upper_bound is None) == (shown == 0)


def test_h4_refuses_impossible_counts() -> None:
    with pytest.raises(ValueError, match="errors"):
        safe_to_show(3, 2)


def test_power_is_the_probability_of_an_allowed_number_of_errors() -> None:
    # 250 shown cases allow 6 errors.
    rate = 0.02
    term, total = (1 - rate) ** 250, 0.0
    for k in range(7):
        total += term
        term *= (250 - k) / (k + 1) * rate / (1 - rate)

    assert power_h4(250, rate) == pytest.approx(total)
    assert power_h4(10, 0.0) == 0.0  # not even a clean run of 10 reaches the bar
    assert power_h4(0, 0.01) == 0.0
