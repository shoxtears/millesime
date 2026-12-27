"""Prices checked on 2026-12-27, held as integer nano-dollars per token.

One dollar per million tokens is 1,000 nano-dollars per token. Batches cost half.
"""

import json
from dataclasses import dataclass

from millesime.llm.errors import UnknownModel
from millesime.llm.messages import LLMRequest

_OVERHEAD_TOKENS = 1_000


@dataclass(frozen=True, slots=True)
class _Price:
    input: int
    output: int
    long_above: int | None = None
    long_input: int = 0
    long_output: int = 0


_PRICES = {
    "claude-haiku-5-5": _Price(100, 500, long_above=100_000, long_input=500, long_output=2_500),
    "claude-sonnet-5-6": _Price(2_000, 10_000),
    "claude-opus-5-6": _Price(4_000, 20_000),
}


def cost_nanousd(model: str, input_tokens: int, output_tokens: int, *, batch: bool = False) -> int:
    price = _PRICES.get(model)
    if price is None:
        raise UnknownModel(model)
    long = price.long_above is not None and input_tokens > price.long_above
    input_price, output_price = (
        (price.long_input, price.long_output) if long else (price.input, price.output)
    )
    cost = input_tokens * input_price + output_tokens * output_price
    return cost // 2 if batch else cost


def worst_case_input_tokens(request: LLMRequest) -> int:
    """A true upper bound on the billed input tokens of a request.

    A token covers at least one byte, so the UTF-8 bytes of everything we send cannot be fewer
    than its tokens. The fixed overhead covers what the API adds around it (message framing and
    the instructions for structured outputs).
    """
    schema = "" if request.json_schema is None else json.dumps(request.json_schema)
    text = request.system + request.prompt + schema
    return len(text.encode()) + _OVERHEAD_TOKENS
