"""The decision rules of the evaluation protocol, so that no number is judged by hand.

A percentile bootstrap alone passes on noise when few units differ: with 33 articles, three
better and none worse, its lower bound is above zero while an exact test gives p = 0.125. So
a gain counts only when the bootstrap bound and an exact one-sided test both show it.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from statistics import median
from typing import Literal

from pydantic import BaseModel

from millesime.evals.binomial import at_most
from millesime.evals.stats import cluster_bootstrap, sign_test_greater, upper_bound

Verdict = Literal["supported", "not_supported", "insufficient_evidence"]

_CONFIDENCE = 0.95
_ALPHA = 0.05
_RESAMPLES = 10_000
_MAX_COST_RATIO = 4
_MAX_ERROR_SHARE = 0.05
# Above this recall@5 the metric is too near its ceiling to show a gain.
_CEILING = Fraction(9, 10)


class Gain(BaseModel, frozen=True):
    """The figures behind "the first side does better", over independent units.

    `better` and `worse` are the units whose difference is above or below zero; `p_value` is
    the exact one-sided test on them.
    """

    difference: float
    lower: float
    upper: float
    better: int
    worse: int
    tied: int
    p_value: float
    seed: int
    resamples: int

    @property
    def shown(self) -> bool:
        return self.lower > 0 and self.p_value < _ALPHA


class H2Result(Gain, frozen=True):
    verdict: Verdict
    reason: str
    cases: int
    agent_grounded: int
    single_grounded: int
    agent_median_cost: float
    single_median_cost: float
    cost_ratio: float | None
    """None when the single pass cost nothing."""


class H3Result(Gain, frozen=True):
    """Recall is article recall@k; differences and recalls give every article the same weight."""

    verdict: Verdict
    reason: str
    k: int
    questions: int
    articles: int
    tuned_recall: float
    base_recall: float


class H3Cutoff(BaseModel, frozen=True):
    k: int
    recall_at_5: float
    articles: int
    questions: int


class H4Result(BaseModel, frozen=True):
    verdict: Verdict
    reason: str
    errors: int
    shown: int
    share: float | None
    upper_bound: float | None
    max_share: float


def agent_worth_its_cost(
    agent: Sequence[bool],
    single: Sequence[bool],
    agent_costs: Sequence[float],
    single_costs: Sequence[float],
    *,
    seed: int,
) -> H2Result:
    """H2. Position i of every argument is the same case: grounded or not, and what it cost."""
    cases = _paired_length(agent, single, agent_costs, single_costs)
    gain = _gain(agent, single, list(range(cases)), seed)
    agent_cost, single_cost = median(agent_costs), median(single_costs)
    ratio = agent_cost / single_cost if single_cost else None
    affordable = agent_cost <= _MAX_COST_RATIO * single_cost
    verdict: Verdict
    if not affordable:
        # A measured miss of the bar: more data on the gain would not change it.
        shown = "a gain is shown" if gain.shown else "no gain is shown"
        verdict = "not_supported"
        reason = f"The median cost is above 4 times the single pass; {shown}."
    elif gain.shown:
        verdict = "supported"
        reason = "The agent is grounded on more cases and its median cost is within the bar."
    else:
        verdict, reason = _without_a_gain(gain, "case")
    return H2Result(
        **gain.model_dump(),
        verdict=verdict,
        reason=reason,
        cases=cases,
        agent_grounded=sum(agent),
        single_grounded=sum(single),
        agent_median_cost=agent_cost,
        single_median_cost=single_cost,
        cost_ratio=ratio,
    )


def h3_cutoff(articles: Sequence[str], found_at_5: Sequence[bool]) -> H3Cutoff:
    """The k at which H3 is decided, chosen on dev from the base embedder in `dense`.

    Position i is one question: its article and whether it was found among the first 5. A
    comparison counts as found when both versions are found, each on its date.
    """
    questions = _paired_length(articles, found_at_5)
    clusters = _clusters([int(found) for found in found_at_5], articles)
    recall = sum(Fraction(c.difference, c.size) for c in clusters) / len(clusters)
    return H3Cutoff(
        k=5 if recall <= _CEILING else 1,
        recall_at_5=float(recall),
        articles=len(clusters),
        questions=questions,
    )


def tuning_helps(
    articles: Sequence[str], tuned: Sequence[bool], base: Sequence[bool], *, k: int, seed: int
) -> H3Result:
    """H3. Position i of every argument is one question: its article and whether each
    embedder found that article among the first `k`, the k of `h3_cutoff`."""
    questions = _paired_length(articles, tuned, base)
    gain = _gain(tuned, base, articles, seed)
    if gain.shown:
        verdict: Verdict = "supported"
        reason = "Both the cluster bootstrap and the sign test show a gain over the articles."
    else:
        verdict, reason = _without_a_gain(gain, "article")
    return H3Result(
        **gain.model_dump(),
        verdict=verdict,
        reason=reason,
        k=k,
        questions=questions,
        articles=len(set(articles)),
        tuned_recall=_mean_over_clusters(tuned, articles),
        base_recall=_mean_over_clusters(base, articles),
    )


def safe_to_show(errors: int, shown: int) -> H4Result:
    """H4. `errors` shown cases with at least one error, out of `shown` shown cases."""
    if not 0 <= errors <= shown:
        raise ValueError(f"{errors} errors cannot come from {shown} shown cases")
    share = errors / shown if shown else None
    bound = upper_bound(errors, shown, _CONFIDENCE) if shown else None
    verdict: Verdict
    if bound is None:
        verdict, reason = "insufficient_evidence", "No case was shown."
    elif bound <= _MAX_ERROR_SHARE:
        verdict, reason = "supported", "The upper bound of the error share is within 5 %."
    elif errors / shown <= _MAX_ERROR_SHARE:
        verdict = "insufficient_evidence"
        reason = "The observed error share is within 5 % but its upper bound is not."
    else:
        verdict, reason = "not_supported", "The observed error share is above 5 %."
    return H4Result(
        verdict=verdict,
        reason=reason,
        errors=errors,
        shown=shown,
        share=share,
        upper_bound=bound,
        max_share=_MAX_ERROR_SHARE,
    )


@cache
def power_h4(n: int, true_rate: float) -> float:
    """The exact probability that H4 passes with n shown cases, each wrong at `true_rate`."""
    allowed = -1
    # The bound grows with the number of errors, so the first failure ends the search.
    while allowed < n and n and upper_bound(allowed + 1, n, _CONFIDENCE) <= _MAX_ERROR_SHARE:
        allowed += 1
    return at_most(allowed, n, true_rate) if allowed >= 0 else 0.0


@dataclass(frozen=True, slots=True)
class _Cluster:
    difference: int
    size: int


def _clusters(values: Sequence[int], labels: Sequence[object]) -> list[_Cluster]:
    """Sums kept as integers, so that a mean difference of zero is exactly zero."""
    totals: dict[object, _Cluster] = {}
    for value, label in zip(values, labels, strict=True):
        before = totals.get(label, _Cluster(0, 0))
        totals[label] = _Cluster(before.difference + value, before.size + 1)
    return list(totals.values())


def _mean_over_clusters(values: Sequence[bool], labels: Sequence[object]) -> float:
    clusters = _clusters([int(value) for value in values], labels)
    return sum(c.difference / c.size for c in clusters) / len(clusters)


def _gain(
    first: Sequence[bool], second: Sequence[bool], labels: Sequence[object], seed: int
) -> Gain:
    differences = [int(a) - int(b) for a, b in zip(first, second, strict=True)]
    clusters = _clusters(differences, labels)
    better = sum(c.difference > 0 for c in clusters)
    worse = sum(c.difference < 0 for c in clusters)
    bootstrap = cluster_bootstrap(
        [c.difference / c.size for c in clusters],
        range(len(clusters)),
        n=_RESAMPLES,
        seed=seed,
    )
    return Gain(
        difference=bootstrap.estimate,
        lower=bootstrap.lower(_CONFIDENCE),
        upper=bootstrap.upper(_CONFIDENCE),
        better=better,
        worse=worse,
        tied=len(clusters) - better - worse,
        p_value=sign_test_greater(better, worse),
        seed=seed,
        resamples=_RESAMPLES,
    )


def _without_a_gain(gain: Gain, unit: str) -> tuple[Verdict, str]:
    if not gain.better and not gain.worse:
        return "insufficient_evidence", f"Both sides gave the same result on every {unit}."
    if gain.upper > 0:
        return "insufficient_evidence", "No gain is shown, but the data do not rule one out."
    return "not_supported", "The upper bound of the difference is not above zero."


def _paired_length(*columns: Sequence[object]) -> int:
    lengths = {len(column) for column in columns}
    if len(lengths) != 1:
        raise ValueError(f"paired inputs differ in length: {sorted(lengths)}")
    if not (length := lengths.pop()):
        raise ValueError("cannot decide on an empty sample")
    return length
