"""An invented corpus and a model that words questions without any API call."""

import hashlib
import json
from collections.abc import Iterable, Mapping
from datetime import date

from training.passages import Passage

from millesime.llm import BatchItem, LLMRequest, RawReply

PROTOCOL = "0a6a91d76eb428558e7eef281cb3fdbc4241f97a"
CLOSED = ("dev", "calibration", "test", "fiscalqa")


def words(tag: str, count: int = 50) -> str:
    """Text that shares no 5-word sequence with the text of another tag."""
    return " ".join(f"mot{tag}x{i}" for i in range(count))


def passage(
    cid: str,
    body: str,
    *,
    version: str = "v1",
    chapter: str = "Chapitre premier",
    start: date = date(1979, 7, 1),
    end: date | None = None,
    num: str = "",
) -> Passage:
    return Passage(
        hash=hashlib.sha256(f"{cid}\0{body}".encode()).hexdigest(),
        cid=cid,
        version_id=f"{cid}-{version}",
        code_id="CODE",
        num=num or cid,
        section_path=f"Livre premier > {chapter} : Impôt > Section I",
        prefix=f"CGI, article {num or cid}\nSection I",
        body=body,
        valid_from=start,
        valid_to=end,
    )


def corpus() -> tuple[list[Passage], dict[str, str]]:
    """60 training articles with two versions each, and a few articles of the closed splits."""
    passages: list[Passage] = []
    splits: dict[str, str] = {}
    for n in range(60):
        cid = f"T{n:02d}"
        splits[cid] = "train"
        amount = f" Le taux est de {n + 2} %." if n % 2 else ""
        chapter = f"Chapitre {n % 3}"
        passages.append(
            passage(cid, words(f"{cid}a") + amount, chapter=chapter, end=date(2000, 1, 1))
        )
        passages.append(
            passage(
                cid,
                words(f"{cid}b") + amount,
                version="v2",
                chapter=chapter,
                start=date(2000, 1, 1),
            )
        )
    for split in CLOSED:
        for n in range(3):
            cid = f"{split}{n}"
            splits[cid] = split
            passages.append(passage(cid, words(cid), chapter=f"Chapitre {n}"))
    return passages, splits


class Worder:
    """Answers each request with a question made of the request's own hash."""

    def __init__(self) -> None:
        self.batches: dict[str, dict[str, LLMRequest]] = {}
        self.replies: dict[str, str] = {}

    def send(self, request: LLMRequest, *, timeout: float) -> RawReply:
        text = json.dumps({"question": f"Que prévoit la règle {request.key()[:12]} ?"})
        return RawReply(text=text, stop_reason="end_turn", input_tokens=300, output_tokens=40)

    def submit_batch(self, requests: Mapping[str, LLMRequest]) -> str:
        batch_id = f"batch-{len(self.batches) + 1}"
        self.batches[batch_id] = dict(requests)
        return batch_id

    def batch_ended(self, batch_id: str) -> bool:
        return True

    def batch_results(self, batch_id: str) -> Iterable[BatchItem]:
        for custom_id, request in self.batches[batch_id].items():
            yield BatchItem(custom_id, self.send(request, timeout=0), None)
