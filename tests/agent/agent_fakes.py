"""A small corpus, a retriever over it and a transport scripted by stage."""

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from pathlib import Path

from millesime.llm import LLM, BatchItem, LLMRequest, RawReply, RecordStore, SpendLedger
from millesime.retrieval.hits import DateRange, Hit
from millesime.store.query import ArticleVersion

CGI = "LEGITEXT000006069577"
CHANGE = date(2015, 1, 1)

LINES = {
    "OLD900": "Le taux de la taxe sur les jardins est fixé à 12 % de la valeur.",
    "NEW900": "Le taux de la taxe sur les jardins est fixé à 15 % de la valeur.",
    "OLD719": "Le droit d'enregistrement prévu au présent article est de 3 % du prix.",
    "NEW719": "Le droit d'enregistrement prévu au présent article est de 5 % du prix.",
    "OTHER": "La redevance sur les serres est de 40 € par an et par serre.",
}


def version(version_id: str, num: str, start: date, end: date | None) -> ArticleVersion:
    line = LINES[version_id]
    return ArticleVersion(
        cid=f"CID-{num}",
        version_id=version_id,
        code_id=CGI,
        num=num,
        version_no=Decimal(1),
        status="VIGUEUR",
        section_path="Livre premier",
        body_html=f"<p>{line}</p>",
        body_text=line,
        nota="",
        valid_from=start,
        valid_to=end,
    )


class Articles:
    def __init__(self) -> None:
        start = date(2000, 1, 1)
        self.versions = (
            version("OLD900", "900", start, CHANGE),
            version("NEW900", "900", CHANGE, None),
            version("OLD719", "719", start, CHANGE),
            version("NEW719", "719", CHANGE, None),
            version("OTHER", "901", start, None),
        )

    def version(self, version_id: str) -> ArticleVersion | None:
        return next((v for v in self.versions if v.version_id == version_id), None)

    def in_force(self, cid: str, on: date) -> ArticleVersion | None:
        return next((v for v in self.timeline(cid) if _holds(v, on)), None)

    def timeline(self, cid: str) -> list[ArticleVersion]:
        return [v for v in self.versions if v.cid == cid]

    def find(
        self, num: str, on: date | None = None, code_id: str | None = None
    ) -> list[ArticleVersion]:
        return [
            v
            for v in self.versions
            if v.num == num
            and (on is None or _holds(v, on))
            and (code_id is None or v.code_id == code_id)
        ]


def _holds(v: ArticleVersion, on: date) -> bool:
    return v.valid_from <= on and (v.valid_to is None or on < v.valid_to)


@dataclass
class FakeRetriever:
    """Returns articles 900 and 901 in the version of the date; 719 is never found by search."""

    articles: Articles = field(default_factory=Articles)
    name: str = "fake"
    requires_date: bool = True
    calls: list[tuple[str, date | None]] = field(default_factory=list)

    def search(self, query: str, as_of: date | None, k: int) -> list[Hit]:
        self.calls.append((query, as_of))
        assert as_of is not None
        found = [v for v in self.articles.versions if v.num in ("900", "901") and _holds(v, as_of)]
        return [
            Hit(
                cid=v.cid,
                version_id=v.version_id,
                num=v.num,
                code_id=v.code_id,
                chunk_hash=v.version_id.encode(),
                text=v.text,
                score=1.0 / rank,
                valid=DateRange(v.valid_from, v.valid_to),
            )
            for rank, v in enumerate(found, start=1)
        ][:k]


@dataclass
class Scripted:
    """`replies` are queues keyed by stage; a stage without a reply must not be called."""

    replies: dict[str, list[object]]
    sent: list[LLMRequest] = field(default_factory=list)
    batches: dict[str, dict[str, LLMRequest]] = field(default_factory=dict)

    def send(self, request: LLMRequest, *, timeout: float) -> RawReply:
        self.sent.append(request)
        return self._reply(request)

    def submit_batch(self, requests: Mapping[str, LLMRequest]) -> str:
        batch_id = f"batch-{len(self.batches) + 1}"
        self.batches[batch_id] = dict(requests)
        return batch_id

    def batch_ended(self, batch_id: str) -> bool:
        return True

    def batch_results(self, batch_id: str) -> Iterable[BatchItem]:
        for custom_id, request in self.batches[batch_id].items():
            self.sent.append(request)
            yield BatchItem(custom_id, self._reply(request), None)

    def stages(self) -> list[str]:
        return [request.stage for request in self.sent]

    def _reply(self, request: LLMRequest) -> RawReply:
        queue = self.replies.get(request.stage)
        assert queue, f"no reply scripted for stage {request.stage!r}"
        reply = queue.pop(0)
        stop_reason = "end_turn"
        if isinstance(reply, tuple):
            reply, stop_reason = reply
        text = reply if isinstance(reply, str) else json.dumps(reply, ensure_ascii=False)
        return RawReply(text=text, stop_reason=stop_reason, input_tokens=100, output_tokens=20)


def scripted_llm(transport: Scripted, directory: Path) -> LLM:
    return LLM(
        mode="live",
        ledger=SpendLedger(directory / "ledger.sqlite"),
        records=RecordStore(directory / "records.sqlite", None),
        transport=transport,
    )


def plan(*queries: str, articles: tuple[str, ...] = ()) -> dict[str, object]:
    return {"queries": list(queries), "articles": list(articles)}


def evidence(
    sufficient: bool, *labels: str, articles: tuple[str, ...] = (), query: str = ""
) -> dict[str, object]:
    return {
        "sufficient": sufficient,
        "labels": list(labels),
        "articles": list(articles),
        "query": query,
    }


def answer(*claims: tuple[str, str, str]) -> dict[str, object]:
    """Claims as (label, date, version id); the quote is the line of that version."""
    return {
        "action": "answer",
        "claims": [
            {
                "passage": label,
                "on": on,
                "subject": "taux",
                "condition": "",
                "value": LINES[version_id].split(" % ")[0].split()[-1],
                "unit": "%",
                "quote": LINES[version_id],
            }
            for label, on, version_id in claims
        ],
        "reason": "",
    }
