"""The only module that talks to the Anthropic SDK."""

from collections.abc import Generator, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import anthropic
from anthropic.types import Message
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from dotenv import dotenv_values
from pydantic import BaseModel, SecretStr

from millesime.llm.errors import MissingKey, OutcomeUnknown, RequestRejected, RetryableStatus
from millesime.llm.messages import LLMRequest

if TYPE_CHECKING:
    import httpx2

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
        with self._translated_errors():
            message = self._client.messages.create(**_params(request), timeout=timeout)
        return _reply(message)

    def submit_batch(self, requests: Mapping[str, LLMRequest]) -> str:
        with self._translated_errors():
            batch = self._client.messages.batches.create(
                requests=[
                    {"custom_id": custom_id, "params": _params(request)}
                    for custom_id, request in requests.items()
                ]
            )
        return batch.id

    def batch_ended(self, batch_id: str) -> bool:
        client = self._client.with_options(max_retries=_FREE_RETRIES)
        with self._translated_errors():
            return client.messages.batches.retrieve(batch_id).processing_status == "ended"

    def batch_results(self, batch_id: str) -> Iterator[BatchItem]:
        client = self._client.with_options(max_retries=_FREE_RETRIES)
        with self._translated_errors():
            for line in client.messages.batches.results(batch_id):
                result = line.result
                if result.type == "succeeded":
                    yield BatchItem(line.custom_id, _reply(result.message), None)
                elif result.type == "errored":
                    reason = self._redact(result.error.error.message)
                    yield BatchItem(line.custom_id, None, f"errored: {reason}")
                else:
                    yield BatchItem(line.custom_id, None, result.type)

    @contextmanager
    def _translated_errors(self) -> Generator[None]:
        """Raise our errors, without the SDK exception chain that holds the request headers."""
        try:
            yield
        except anthropic.APIStatusError as error:
            status, message = error.status_code, self._redact(error.message)
            if status == 429 or status >= 500:
                retry_after = _seconds(error.response.headers.get("retry-after"))
                raise RetryableStatus(status, message, retry_after=retry_after) from None
            raise RequestRejected(status, message) from None
        except anthropic.APIConnectionError as error:
            raise OutcomeUnknown(self._redact(error.message)) from None

    def _redact(self, text: str) -> str:
        return text.replace(self._key.get_secret_value(), "[redacted]")


def _params(request: LLMRequest) -> MessageCreateParamsNonStreaming:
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


def _reply(message: Message) -> RawReply:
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
