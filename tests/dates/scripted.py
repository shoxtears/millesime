"""A transport that answers each question with its recorded reply."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from millesime.llm import LLM, BatchItem, LLMRequest, RawReply, RecordStore, SpendLedger


@dataclass
class ScriptedTransport:
    """`replies` are keyed by question; an unknown question means the model was not expected."""

    replies: Mapping[str, str]
    stop_reason: str = "end_turn"
    sent: list[LLMRequest] = field(default_factory=list)

    def send(self, request: LLMRequest, *, timeout: float) -> RawReply:
        self.sent.append(request)
        text = next(text for question, text in self.replies.items() if question in request.prompt)
        return RawReply(text=text, stop_reason=self.stop_reason, input_tokens=300, output_tokens=60)

    def submit_batch(self, requests: Mapping[str, LLMRequest]) -> str:
        raise NotImplementedError

    def batch_ended(self, batch_id: str) -> bool:
        raise NotImplementedError

    def batch_results(self, batch_id: str) -> Iterable[BatchItem]:
        raise NotImplementedError


def llm_answering(transport: ScriptedTransport, directory: Path) -> LLM:
    return LLM(
        mode="live",
        ledger=SpendLedger(directory / "ledger.sqlite"),
        records=RecordStore(directory / "records.sqlite", None),
        transport=transport,
    )
