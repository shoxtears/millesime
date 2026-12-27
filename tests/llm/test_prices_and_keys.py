import pytest
from fakes import HAIKU, request

from millesime.llm import UnknownModel, cost_nanousd, worst_case_input_tokens


def test_key_ignores_stage_but_not_sample():
    assert request(stage="a").key() == request(stage="b").key()
    assert request(sample=0).key() != request(sample=1).key()


def test_cost_is_in_nanodollars_and_batch_is_half():
    assert cost_nanousd("claude-sonnet-5-6", 1_000, 1_000) == 12_000_000
    assert cost_nanousd("claude-opus-5-6", 1_000, 1_000, batch=True) == 12_000_000


def test_haiku_charges_more_above_the_long_prompt_threshold():
    assert cost_nanousd(HAIKU, 100_000, 10) == 100_000 * 100 + 10 * 500
    assert cost_nanousd(HAIKU, 100_001, 10) == 100_001 * 500 + 10 * 2500


def test_unknown_model_raises():
    with pytest.raises(UnknownModel):
        cost_nanousd("claude-unknown", 1, 1)


def test_input_bound_counts_utf8_bytes_of_every_part():
    plain = request(system="", prompt="")
    accented = request(system="é", prompt="€", json_schema={"type": "object"})

    assert worst_case_input_tokens(plain) == 1000
    assert worst_case_input_tokens(accented) == 1000 + 2 + 3 + len('{"type": "object"}')
