"""The statistics of the evaluation protocol."""

from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from millesime.evals.binomial import confidence_limits, p_value


@dataclass(frozen=True, slots=True)
class Bootstrap:
    estimate: float
    samples: NDArray[np.float64]

    def lower(self, conf: float) -> float:
        """One-sided lower confidence bound."""
        return float(np.quantile(self.samples, 1 - conf))

    def upper(self, conf: float) -> float:
        """One-sided upper confidence bound."""
        return float(np.quantile(self.samples, conf))

    def interval(self, conf: float) -> tuple[float, float]:
        """Two-sided percentile interval."""
        tail = (1 - conf) / 2
        return float(np.quantile(self.samples, tail)), float(np.quantile(self.samples, 1 - tail))


def cluster_bootstrap(
    values: Sequence[float],
    clusters: Iterable[Hashable],
    weights: Literal["equal_clusters"] | None = None,
    n: int = 10_000,
    *,
    seed: int,
) -> Bootstrap:
    """Bootstrap of a mean, resampling whole clusters. For a paired test pass differences."""
    labels = list(clusters)
    if len(labels) != len(values):
        raise ValueError("values and clusters differ in length")
    if not labels:
        raise ValueError("cannot bootstrap an empty sample")

    index: dict[Hashable, int] = {}
    codes = np.array([index.setdefault(label, len(index)) for label in labels])
    sums = np.bincount(codes, weights=np.asarray(values, dtype=np.float64))
    sizes = np.bincount(codes).astype(np.float64)
    if weights == "equal_clusters":
        sums, sizes = sums / sizes, np.ones_like(sizes)

    draws = np.random.default_rng(seed).integers(0, len(index), size=(n, len(index)))
    samples = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    return Bootstrap(estimate=float(sums.sum() / sizes.sum()), samples=samples)


def mcnemar_exact(a: Sequence[bool], b: Sequence[bool]) -> float:
    """Two-sided exact McNemar p-value for paired outcomes."""
    pairs = list(zip(a, b, strict=True))
    only_a = sum(x and not y for x, y in pairs)
    discordant = sum(x != y for x, y in pairs)
    return p_value(only_a, discordant) if discordant else 1.0


def sign_test_greater(better: int, worse: int) -> float:
    """Exact one-sided p-value that units which differ favour the first side.

    With paired outcomes this is the one-sided McNemar test. 1.0 when nothing differs.
    """
    return p_value(better, better + worse, "greater") if better + worse else 1.0


def upper_bound(k: int, n: int, conf: float = 0.95) -> float:
    """One-sided Clopper-Pearson upper bound for k successes out of n."""
    # scipy answers for no trials at all, and "0 of 0" must not read as a measurement.
    if n < 1:
        raise ValueError("k successes out of no trials have no bound")
    return confidence_limits(k, n, conf, "less")[1]


def lower_bound(k: int, n: int, conf: float = 0.95) -> float:
    """One-sided Clopper-Pearson lower bound for k successes out of n."""
    return confidence_limits(k, n, conf, "greater")[0]


def holm(p_values: Mapping[str, float]) -> dict[str, float]:
    """Holm's step-down adjustment, in the input's order."""
    adjusted: dict[str, float] = {}
    running = 0.0
    for rank, (name, p) in enumerate(sorted(p_values.items(), key=lambda item: item[1])):
        running = max(running, min(1.0, (len(p_values) - rank) * p))
        adjusted[name] = running
    return {name: adjusted[name] for name in p_values}
