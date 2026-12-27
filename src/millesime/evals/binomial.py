"""The exact binomial test of scipy, typed. scipy ships no stubs, so it is used only here."""

# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

from typing import Literal

from scipy.stats import binom, binomtest

Alternative = Literal["two-sided", "less", "greater"]


def p_value(k: int, n: int, side: Alternative = "two-sided") -> float:
    """Against a success probability of one half; "greater" asks for that many or more."""
    return float(binomtest(k, n, alternative=side).pvalue)


def at_most(k: int, n: int, rate: float) -> float:
    """Probability of k successes or fewer out of n."""
    return float(binom.cdf(k, n, rate))


def confidence_limits(k: int, n: int, conf: float, side: Alternative) -> tuple[float, float]:
    """Clopper-Pearson limits; "less" gives a one-sided upper one, "greater" a lower one."""
    limits = binomtest(k, n, alternative=side).proportion_ci(conf, method="exact")
    return float(limits.low), float(limits.high)


def probability(k: int, n: int, rate: float) -> float:
    """Of exactly k successes out of n."""
    return float(binom.pmf(k, n, rate))


def upper_tail(k: int, n: int, rate: float) -> float:
    """Probability of k successes or more out of n."""
    return float(binom.sf(k - 1, n, rate))


def critical_count(n: int, alpha: float) -> int:
    """The fewest successes out of n that a one-sided test against one half puts below `alpha`;
    n + 1 when none does."""
    k = int(binom.isf(alpha, n, 0.5))
    while upper_tail(k, n, 0.5) >= alpha:
        k += 1
    return k
