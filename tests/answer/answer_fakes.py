"""An in-memory corpus, hits and a scripted transport, so no test needs a database or the API."""

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from pathlib import Path

from millesime.llm import LLM, BatchItem, LLMRequest, RawReply, RecordStore, SpendLedger
from millesime.store.query import ArticleVersion

MODEL = "claude-haiku-5-5"

OLD = "LEGIARTI-OLD"
NEW = "LEGIARTI-NEW"
OLD_LINES = (
    "Le taux de la taxe sur les jardins est fixé à 12 % pour les années 2010 à 2014.",
    "La redevance est de 1 500 € par an pour les serres de plus de deux étages.",
)
NEW_LINES = (
    "Le taux de la taxe sur les jardins est fixé à 33 1/3 % à compter du 1er janvier 2015.",
    "La redevance est de 2\u00a0p.\u00a0100 du loyer.",
    "Taux réduit : 5 %.",
)


def version(
    version_id: str,
    lines: tuple[str, ...],
    valid_from: date,
    valid_to: date | None,
    *,
    nota: str = "",
    num: str = "900",
) -> ArticleVersion:
    return ArticleVersion(
        cid="CID-900",
        version_id=version_id,
        code_id="LEGITEXT000006069577",
        num=num,
        version_no=Decimal(1),
        status="VIGUEUR",
        section_path="Livre premier",
        body_html="".join(f"<p>{line}</p>" for line in lines),
        body_text=" ".join(lines),
        nota=nota,
        valid_from=valid_from,
        valid_to=valid_to,
    )


class Corpus:
    def __init__(self, *versions: ArticleVersion) -> None:
        self._versions = versions or (
            version(OLD, OLD_LINES, date(2010, 1, 1), date(2015, 1, 1)),
            version(NEW, NEW_LINES, date(2015, 1, 1), None),
        )

    def version(self, version_id: str) -> ArticleVersion | None:
        return next((v for v in self._versions if v.version_id == version_id), None)

    def in_force(self, cid: str, on: date) -> ArticleVersion | None:
        return next(
            (
                v
                for v in self._versions
                if v.cid == cid and v.valid_from <= on and (v.valid_to is None or on < v.valid_to)
            ),
            None,
        )


@dataclass(frozen=True)
class Span:
    """Days a version applies, `end` excluded."""

    start: date = date(1900, 1, 1)
    end: date | None = None

    def __contains__(self, on: date) -> bool:
        return self.start <= on and (self.end is None or on < self.end)


@dataclass(frozen=True)
class FakeHit:
    version_id: str
    text: str = "texte"
    num: str = "900"
    code_id: str = "LEGITEXT000006069577"
    cid: str = "CID-900"
    valid: Span = Span()
    context: str = ""


@dataclass
class ScriptedTransport:
    """Replies in order. A dict is sent as JSON; a pair sets the stop reason."""

    replies: list[object]
    sent: list[LLMRequest] = field(default_factory=list)

    def send(self, request: LLMRequest, *, timeout: float) -> RawReply:
        self.sent.append(request)
        reply = self.replies.pop(0)
        stop_reason = "end_turn"
        if isinstance(reply, tuple):
            reply, stop_reason = reply
        text = reply if isinstance(reply, str) else json.dumps(reply, ensure_ascii=False)
        return RawReply(text=text, stop_reason=stop_reason, input_tokens=100, output_tokens=20)

    def submit_batch(self, requests: Mapping[str, LLMRequest]) -> str:
        raise NotImplementedError

    def batch_ended(self, batch_id: str) -> bool:
        raise NotImplementedError

    def batch_results(self, batch_id: str) -> Iterable[BatchItem]:
        raise NotImplementedError


def scripted_llm(transport: ScriptedTransport, directory: Path) -> LLM:
    return LLM(
        mode="live",
        ledger=SpendLedger(directory / "ledger.sqlite"),
        records=RecordStore(directory / "records.sqlite", None),
        transport=transport,
    )
