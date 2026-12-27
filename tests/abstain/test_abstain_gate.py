import pytest
from abstain_fakes import answered, features

from millesime.abstain.gate import ABSTAIN_REASON, Gate, decide, fit, load_gate, save_gate
from millesime.schema import Answer


def rows(n: int = 12):
    """Errors have low reranker scores; everything else is noise."""
    return [
        (features(0.2 + 0.05 * (i % 3) if i % 3 == 0 else 0.8 + 0.01 * i), i % 3 == 0, f"art{i}")
        for i in range(n)
    ]


def gate(threshold: float = 0.0) -> Gate:
    return fit(rows()).model_copy(update={"threshold": threshold})


def test_fit_ranks_a_likely_error_below_a_likely_right_answer():
    model = fit(rows())

    assert model.score(features(0.85)) > model.score(features(0.2))


def test_rows_of_one_article_share_a_total_weight_of_one():
    base = rows()
    tripled = [*base, base[0], base[0], base[0]]
    first, second = fit(base), fit(tripled)

    assert second.weights == pytest.approx(first.weights, abs=1e-6)
    assert second.intercept == pytest.approx(first.intercept, abs=1e-6)


def test_the_gate_round_trips_through_json_byte_for_byte(tmp_path):
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    save_gate(gate(0.25), first)

    loaded = load_gate(first)
    save_gate(loaded, second)

    assert loaded == gate(0.25)
    assert first.read_bytes() == second.read_bytes()


def test_decide_never_shows_an_answer_with_a_violation():
    lenient = gate(threshold=0.0)

    refused = decide(answered(), features(0.99, violations=1), lenient)

    assert refused == Answer(action="refuse", reason=ABSTAIN_REASON)
    assert decide(answered(), features(0.99), lenient) == answered()


def test_decide_refuses_below_the_threshold_and_leaves_other_actions_alone():
    strict = gate(threshold=1.0)
    ask = Answer(action="ask", reason="Précisez la date.")

    assert decide(answered(), features(0.99), strict).action == "refuse"
    assert decide(ask, features(0.99, violations=1), strict) == ask


def test_a_gate_that_has_not_been_calibrated_shows_nothing():
    assert decide(answered(), features(0.99), fit(rows())).action == "refuse"


def test_without_a_single_error_the_reranker_score_orders():
    model = fit([(features(0.1 * i), False, f"art{i}") for i in range(1, 6)])

    assert model.features == ("top_score",)
    assert model.score(features(0.9)) > model.score(features(0.1))


def test_falls_back_to_one_feature_when_the_model_does_not_beat_the_constant():
    # Nothing tells errors apart.
    noise = [(features(0.5), i % 2 == 0, f"art{i}") for i in range(10)]

    model = fit(noise)

    assert len(model.features) == 1
