import numpy as np
import pytest

from millesime.evals.stats import cluster_bootstrap, holm, lower_bound, mcnemar_exact, upper_bound


@pytest.mark.parametrize(
    ("k", "n", "below"), [(6, 250, True), (7, 250, False), (8, 300, True), (9, 300, False)]
)
def test_upper_bound_around_the_five_percent_bar(k: int, n: int, below: bool) -> None:
    assert (upper_bound(k, n) < 0.05) is below


def test_bounds_at_the_edges() -> None:
    assert upper_bound(0, 250) == pytest.approx(1 - 0.05 ** (1 / 250))
    assert upper_bound(10, 10) == 1.0
    assert lower_bound(0, 10) == 0.0
    assert lower_bound(10, 10) == pytest.approx(0.05 ** (1 / 10))
    assert lower_bound(3, 20) == pytest.approx(1 - upper_bound(17, 20))


def test_bootstrap_agrees_with_the_analytic_error_for_independent_data() -> None:
    values = np.random.default_rng(1).normal(size=400).tolist()
    result = cluster_bootstrap(values, range(400), seed=7)
    error = np.std(values) / np.sqrt(400)
    assert result.estimate == pytest.approx(np.mean(values))
    low, high = result.interval(0.95)
    assert low == pytest.approx(result.estimate - 1.96 * error, abs=0.15 * error)
    assert high == pytest.approx(result.estimate + 1.96 * error, abs=0.15 * error)
    assert result.lower(0.95) == pytest.approx(result.estimate - 1.645 * error, abs=0.15 * error)


def test_same_seed_gives_the_same_result() -> None:
    values, clusters = [0, 1, 1, 0, 1], ["a", "a", "b", "c", "c"]
    first = cluster_bootstrap(values, clusters, n=500, seed=3)
    second = cluster_bootstrap(values, clusters, n=500, seed=3)
    other = cluster_bootstrap(values, clusters, n=500, seed=4)
    assert np.array_equal(first.samples, second.samples)
    assert not np.array_equal(first.samples, other.samples)


def test_clusters_widen_the_interval() -> None:
    values = [i % 2 for i in range(20) for _ in range(10)]
    independent = cluster_bootstrap(values, range(200), seed=1).interval(0.95)
    clustered = cluster_bootstrap(values, [i // 10 for i in range(200)], seed=1).interval(0.95)
    assert clustered[1] - clustered[0] > 2 * (independent[1] - independent[0])


def test_equal_cluster_weights_give_the_mean_of_cluster_means() -> None:
    values, clusters = [1, 1, 1, 0], ["a", "a", "a", "b"]
    assert cluster_bootstrap(values, clusters, seed=1).estimate == 0.75
    equal = cluster_bootstrap(values, clusters, weights="equal_clusters", seed=1)
    assert equal.estimate == 0.5
    assert set(equal.samples.tolist()) == {0.0, 0.5, 1.0}


def test_bootstrap_rejects_mismatched_or_empty_input() -> None:
    with pytest.raises(ValueError, match="length"):
        cluster_bootstrap([1.0], [1, 2], seed=1)
    with pytest.raises(ValueError, match="empty"):
        cluster_bootstrap([], [], seed=1)


def test_mcnemar_exact() -> None:
    a = [True] * 9 + [False] + [True] * 5
    b = [False] * 9 + [True] + [True] * 5
    assert mcnemar_exact(a, b) == pytest.approx(2 * (1 + 10) / 2**10)
    assert mcnemar_exact(b, a) == mcnemar_exact(a, b)
    assert mcnemar_exact([True], [True]) == 1.0


def test_holm() -> None:
    adjusted = holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.5})
    assert adjusted == pytest.approx({"a": 0.04, "c": 0.09, "b": 0.09, "d": 0.5})
    assert holm({"a": 0.6, "b": 0.7}) == {"a": 1.0, "b": 1.0}


def test_a_bound_on_nothing_is_refused() -> None:
    with pytest.raises(ValueError, match="k"):
        upper_bound(0, 0)
