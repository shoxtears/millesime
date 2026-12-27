"""A transport that answers from memory, so no test talks to the API."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from millesime.llm import BatchItem, LLMRequest, RawReply

HAIKU = "claude-haiku-5-5"


def request(prompt: str = "Quel taux ?", **changes: object) -> LLMRequest:
    values: dict[str, object] = {
        "model": HAIKU,
        "system": "Réponds en citant l'article.",
        "prompt": prompt,
        "max_tokens": 1000,
        "stage": "test",
    }
    return LLMRequest.model_validate(values | changes)


def reply(text: str = "15 %", input_tokens: int = 100, output_tokens: int = 20) -> RawReply:
    return RawReply(
        text=text,
        stop_reason="end_turn",
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )


@dataclass
class FakeTransport:
    """`failures` are raised by successive sends before any reply is returned."""

    failures: list[Exception] = field(default_factory=list)
    sent: list[LLMRequest] = field(default_factory=list)
    batches: dict[str, dict[str, LLMRequest]] = field(default_factory=dict)
    ended: bool = True
    failing_prompts: set[str] = field(default_factory=set)

    def send(self, request: LLMRequest, *, timeout: float) -> RawReply:
        self.sent.append(request)
        if self.failures:
            raise self.failures.pop(0)
        return reply(text=f"réponse: {request.prompt}")

    def submit_batch(self, requests: Mapping[str, LLMRequest]) -> str:
        batch_id = f"batch-{len(self.batches) + 1}"
        self.batches[batch_id] = dict(requests)
        return batch_id

    def batch_ended(self, batch_id: str) -> bool:
        if not self.ended:
            raise KeyboardInterrupt  # the process dies while it waits
        return True

    def batch_results(self, batch_id: str) -> Iterable[BatchItem]:
        for custom_id, item in reversed(self.batches[batch_id].items()):
            if item.prompt in self.failing_prompts:
                yield BatchItem(custom_id=custom_id, reply=None, error="expired")
            else:
                yield BatchItem(
                    custom_id=custom_id, reply=reply(text=f"réponse: {item.prompt}"), error=None
                )
