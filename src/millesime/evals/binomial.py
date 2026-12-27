"""The exact binomial test of scipy, typed. scipy ships no stubs, so it is used only here."""

# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

from typing import Literal

from scipy.stats import binomtest

Alternative = Literal["two-sided", "less", "greater"]


def p_value(k: int, n: int) -> float:
    """Two-sided, against a success probability of one half."""
    return float(binomtest(k, n).pvalue)


def confidence_limits(k: int, n: int, conf: float, side: Alternative) -> tuple[float, float]:
    """Clopper-Pearson limits; "less" gives a one-sided upper one, "greater" a lower one."""
    limits = binomtest(k, n, alternative=side).proportion_ci(conf, method="exact")
    return float(limits.low), float(limits.high)
