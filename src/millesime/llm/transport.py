"""The only module that talks to the Anthropic SDK."""

from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from dotenv import dotenv_values
from pydantic import BaseModel, SecretStr

from millesime.llm.errors import MissingKey, OutcomeUnknown, RequestRejected, RetryableStatus
from millesime.llm.messages import LLMRequest

if TYPE_CHECKING:
    import httpx2
    from anthropic.types import Message
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming

_KEY_NAME = "ANTHROPIC_API_KEY"
# Set explicitly so that an ANTHROPIC_BASE_URL in the environment cannot receive the key.
_BASE_URL = "https://api.anthropic.com"
# Polling and reading results cost nothing, so the SDK may retry them on its own.
_FREE_RETRIES = 4


class RawReply(BaseModel, frozen=True):
    text: str
    stop_reason: str
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True, slots=True)
class BatchItem:
    """One line of batch results: a reply, or the reason there is none."""

    custom_id: str
    reply: RawReply | None
    error: str | None


class Transport(Protocol):
    def send(self, request: LLMRequest, *, timeout: float) -> RawReply: ...

    def submit_batch(self, requests: Mapping[str, LLMRequest]) -> str:
        """`requests` maps each custom id to its request; returns the batch id."""
        ...

    def batch_ended(self, batch_id: str) -> bool: ...

    def batch_results(self, batch_id: str) -> Iterable[BatchItem]:
        """In any order."""
        ...


class AnthropicTransport:
    def __init__(self, env_file: Path, *, http_client: "httpx2.Client | None" = None) -> None:
        # The SDK is imported on first use: replay and recorded mode must run without it.
        import anthropic

        value = dotenv_values(env_file, interpolate=False).get(_KEY_NAME)
        if not value:
            raise MissingKey(f"{_KEY_NAME} not found in {env_file}")
        self._key = SecretStr(value)
        # No SDK retries: every attempt that can be billed needs its own reservation.
        self._client = anthropic.Anthropic(
            api_key=self._key.get_secret_value(),
            base_url=_BASE_URL,
            max_retries=0,
            http_client=http_client,
        )

    def send(self, request: LLMRequest, *, timeout: float) -> RawReply:
        return _reply(
            self._call(lambda: self._client.messages.create(**_params(request), timeout=timeout))
        )

    def submit_batch(self, requests: Mapping[str, LLMRequest]) -> str:
        batch = self._call(
            lambda: self._client.messages.batches.create(
                requests=[
                    {"custom_id": custom_id, "params": _params(request)}
                    for custom_id, request in requests.items()
                ]
            )
        )
        return batch.id

    def batch_ended(self, batch_id: str) -> bool:
        client = self._client.with_options(max_retries=_FREE_RETRIES)
        batch = self._call(lambda: client.messages.batches.retrieve(batch_id))
        return batch.processing_status == "ended"

    def batch_results(self, batch_id: str) -> Iterator[BatchItem]:
        client = self._client.with_options(max_retries=_FREE_RETRIES)
        lines = self._call(lambda: iter(client.messages.batches.results(batch_id)))
        while (line := self._call(lambda: next(lines, None))) is not None:
            result = line.result
            if result.type == "succeeded":
                yield BatchItem(line.custom_id, _reply(result.message), None)
            elif result.type == "errored":
                reason = self._redact(result.error.error.message)
                yield BatchItem(line.custom_id, None, f"errored: {reason}")
            else:
                yield BatchItem(line.custom_id, None, result.type)

    def _call[T](self, operation: Callable[[], T]) -> T:
        """Run an SDK call and raise our errors in place of the SDK's.

        The SDK exception holds the request headers, key included. Ours is raised after the
        `except` block has ended, so that neither `__cause__` nor `__context__` leads to it.
        """
        import anthropic

        try:
            return operation()
        except anthropic.APIStatusError as error:
            status, message = error.status_code, self._redact(error.message)
            if status == 429 or status >= 500:
                retry_after = _seconds(error.response.headers.get("retry-after"))
                failure = RetryableStatus(status, message, retry_after=retry_after)
            else:
                failure = RequestRejected(status, message)
        except anthropic.APIConnectionError as error:
            failure = OutcomeUnknown(self._redact(error.message))
        raise failure from None

    def _redact(self, text: str) -> str:
        return text.replace(self._key.get_secret_value(), "[redacted]")


def _params(request: LLMRequest) -> "MessageCreateParamsNonStreaming":
    # No temperature (these models reject it) and no thinking block (adaptive by default).
    params: MessageCreateParamsNonStreaming = {
        "model": request.model,
        "max_tokens": request.max_tokens,
        "messages": [{"role": "user", "content": request.prompt}],
        "output_config": {"effort": request.effort},
    }
    if request.system:
        params["system"] = request.system
    if request.json_schema is not None:
        params["output_config"] = {
            "effort": request.effort,
            "format": {"type": "json_schema", "schema": dict(request.json_schema)},
        }
    return params


def _reply(message: "Message") -> RawReply:
    return RawReply(
        text="".join(block.text for block in message.content if block.type == "text"),
        stop_reason=message.stop_reason or "",
        input_tokens=message.usage.input_tokens,
        output_tokens=message.usage.output_tokens,
    )


def _seconds(header: str | None) -> float | None:
    try:
        return None if header is None else float(header)
    except ValueError:
        return None
