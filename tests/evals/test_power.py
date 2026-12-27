import pytest

from millesime.evals.power import mcnemar_power


@pytest.mark.parametrize(("gain", "power"), [(0.01, 0.199), (0.02, 0.591)])
def test_power_at_the_planned_size_and_the_share_seen_on_dev(gain, power):
    assert mcnemar_power(420, 0.04, gain) == pytest.approx(power, abs=0.0005)


def test_a_gain_above_the_share_of_differing_cases_is_not_possible():
    assert mcnemar_power(420, 0.01, 0.02) is None
    assert mcnemar_power(420, 0.0, 0.01) is None


def test_one_case_cannot_reach_significance():
    assert mcnemar_power(1, 1.0, 1.0) == 0.0
