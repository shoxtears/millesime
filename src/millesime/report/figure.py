"""One number of `results.json`: its value and everything needed to check it."""

import hashlib

from pydantic import BaseModel

from millesime.evals.stats import cluster_bootstrap, lower_bound, upper_bound

_RESAMPLES = 10_000
_DIGITS = 6
EXACT = "exact Clopper-Pearson, two-sided 95%"
UPPER = "exact Clopper-Pearson, one-sided 95% upper bound"
CLUSTERS = "percentile bootstrap over articles, two-sided 95%"


class Figure(BaseModel, frozen=True):
    """`count` is the numerator of a share; `interval` may have one open side."""

    value: float | None
    n: int
    count: int | None = None
    interval: tuple[float | None, float | None] | None = None
    method: str
    runs: tuple[str, ...] = ()
    source: str | None = None


def seed(protocol_commit: str, purpose: str) -> int:
    """Bootstrap seeds are derived from the protocol commit like all others."""
    return int(hashlib.sha256(f"{protocol_commit}:{purpose}".encode()).hexdigest()[:8], 16)


def rounded(value: float) -> float:
    """So that the file does not differ between platforms in the last bits."""
    return round(value, _DIGITS)


def share(count: int, n: int, runs: tuple[str, ...]) -> Figure:
    """A share of independent cases."""
    if not n:
        return Figure(value=None, n=0, count=0, method=EXACT, runs=runs)
    bounds = (lower_bound(count, n, 0.975), upper_bound(count, n, 0.975))
    return Figure(
        value=rounded(count / n),
        n=n,
        count=count,
        interval=(rounded(bounds[0]), rounded(bounds[1])),
        method=EXACT,
        runs=runs,
    )


def clustered(found: list[bool], articles: list[str], at: int, runs: tuple[str, ...]) -> Figure:
    """A share of questions whose articles are not independent. `at` is the bootstrap seed."""
    bootstrap = cluster_bootstrap([float(f) for f in found], articles, n=_RESAMPLES, seed=at)
    low, high = bootstrap.interval(0.95)
    # When every question agrees each resample gives the same share: a width of zero would
    # read as certainty.
    agreed = sum(found) in (0, len(found))
    return Figure(
        value=rounded(bootstrap.estimate),
        n=len(found),
        count=sum(found),
        interval=None if agreed else (rounded(low), rounded(high)),
        method=CLUSTERS,
        runs=runs,
    )
