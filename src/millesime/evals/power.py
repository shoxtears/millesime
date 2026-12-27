"""The power of the test behind H2: what a verdict of no gain can and cannot mean."""

from millesime.evals.binomial import critical_count, probability, upper_tail

DEV_DISCORDANCE = 0.04
"""Share of dev cases on which the two systems differed (PREREG section 9, item 8)."""
_ALPHA = 0.05


def mcnemar_power(cases: int, share: float, gain: float) -> float | None:
    """Unconditional power of the one-sided exact McNemar test at 5% for a true `gain`.

    `share` of the cases differ between the two systems, so their number is binomial. None
    when the gain is above that share, which no split of the differing cases can produce.
    """
    if gain > share:
        return None
    # Among the cases that differ, the probability that the better system is the right one.
    better = (share + gain) / (2 * share)
    return sum(
        probability(differing, cases, share)
        * upper_tail(critical_count(differing, _ALPHA), differing, better)
        for differing in range(cases + 1)
    )
