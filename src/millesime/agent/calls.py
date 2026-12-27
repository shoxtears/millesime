"""A model call that must return JSON of a given shape, asked a second time if it does not."""

from collections.abc import Callable

from pydantic import JsonValue, ValidationError

from millesime.llm import LLM, LLMRequest

# Out of the range of the repeated samples of a run, as in the answerer.
_RETRY_OFFSET = 100


def ask_json[T](
    llm: LLM,
    parse: Callable[[str], T],
    *,
    model: str,
    system: str,
    prompt: str,
    schema: dict[str, JsonValue],
    max_tokens: int,
    sample: int,
    stage: str,
) -> T | None:
    """None on a refusal, a cut-off reply or two invalid ones. `parse` raises `ValueError`."""
    for attempt in (sample, sample + _RETRY_OFFSET):
        response = llm.call(
            LLMRequest(
                model=model,
                system=system,
                prompt=prompt,
                max_tokens=max_tokens,
                effort="low",
                json_schema=schema,
                sample=attempt,
                stage=stage,
            )
        )
        if response.stop_reason != "end_turn":
            return None
        try:
            return parse(response.text)
        except (ValueError, ValidationError):
            continue
    return None
