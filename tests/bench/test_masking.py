import json
import subprocess
from collections.abc import Callable
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from millesime.bench import masking
from millesime.bench.codex_cli import CodexClient
from millesime.config import Settings
from millesime.data.corpus import FiscalQuestion, RawVersion, load_questions, load_versions
from millesime.evals.runs import open_masked_set
from millesime.llm import LLM, BatchItem, LLMRequest, RawReply, RecordStore, SpendLedger

ANNOTATIONS = Path(__file__).parents[2] / "data" / "bench" / "fiscalqa_mask_spans.json"
CGI = "LEGITEXT000006069577"


def test_annotated_wordings_lose_every_article_reference():
    annotations = masking.load_annotations(ANNOTATIONS)

    assert len(annotations) == 35
    for wording, spans in annotations.items():
        assert masking.article_references(masking.mask(wording, spans), ()) == [], wording


@pytest.mark.parametrize(
    "text",
    [
        "selon l'article 83 du CGI",
        "d'après cet article",
        "(art. 5 du CGI)",
        "au titre du I de l'exonération",
        "le revenu (2° bis) du foyer",
        "mentionnées au d du 2",
        "la limite du 1466 A est-elle",
        "le régime 50-0 s'applique",
        "prévu par L. 441-3 CCH",
    ],
)
def test_the_detector_sees_references_in_any_form(text):
    assert masking.article_references(text, ("1466 A", "50-0", "83"))


def test_amounts_and_dates_are_not_references():
    text = "La déduction de 10 % et de 100 000 € en vigueur au 1er juillet 1994 à 350 kilovolts"

    assert masking.article_references(text, ("1466 A", "200", "10")) == []


@pytest.mark.corpus
def test_masked_prompt_has_no_article_reference():
    data_dir = Settings.load().data_dir
    questions = load_questions(data_dir)
    numbers = {version.num for version in load_versions(data_dir)}
    annotations = masking.load_annotations(ANNOTATIONS)

    masked = [masking.mask_question(q, annotations) for q in questions]

    found = {m.qid: masking.article_references(m.masked_prompt, numbers) for m in masked}
    assert {qid: refs for qid, refs in found.items() if refs} == {}
    named = [m for m in masked if m.stratum == "named"]
    controls = [m for m in masked if m.stratum == "never_named"]
    assert (len(named), len(controls)) == (175, 34)
    assert all(m.masked_prompt == m.original_prompt for m in controls)
    assert all(m.masked_prompt != m.original_prompt for m in named)
    assert len({masking.wording_of(q) for q in questions}) == 56


def version(number: str, text: str) -> RawVersion:
    return RawVersion(
        version_id=f"v-{number}",
        cid=f"c-{number}",
        num=number,
        status="VIGUEUR",
        html=f"<p>{text}</p>",
        text=text,
        nota="",
        start=date(1990, 1, 1),
        end=date(2999, 1, 1),
        version_no=Decimal(1),
        code_id=CGI,
        section_path="",
    )


CORPUS = [
    version("1", "La redevance des mines sur le pétrole est de 715 euros."),
    *[version(str(n), f"La redevance numéro {n} des mines est autre.") for n in range(2, 14)],
]


def question(qid: str, subject: str, reference: str = " (art. 1)") -> FiscalQuestion:
    asked = f"quel est le tarif de la redevance des mines {subject}{reference} ?"
    return FiscalQuestion(
        qid=qid,
        prompt=f"Au 12 mars 2001, {asked}",
        date_anchor=date(2001, 3, 12),
        code="CGI",
        article_cid="c-1",
        version_id="v-1",
        canonical_answer="715 €",
    )


def annotations_for(*questions: FiscalQuestion) -> dict[str, tuple[masking.Span, ...]]:
    spans = {}
    for q in questions:
        wording = masking.wording_of(q)
        start = wording.index(" (art. 1)")
        spans[wording] = (
            masking.Span(start=start, end=start + 9, text=" (art. 1)", replacement=""),
        )
    return spans


class Answering:
    """A vendor that names the candidates whose text contains one of the words."""

    def __init__(self, choose: Callable[[str, list[dict]], list[str]]) -> None:
        self.choose = choose
        self.batches: dict[str, dict[str, LLMRequest]] = {}

    def send(self, request: LLMRequest, *, timeout: float) -> RawReply:
        raise NotImplementedError

    def submit_batch(self, requests):
        batch_id = f"b{len(self.batches)}"
        self.batches[batch_id] = dict(requests)
        return batch_id

    def batch_ended(self, batch_id):
        return True

    def batch_results(self, batch_id):
        for key, request in self.batches[batch_id].items():
            data = json.loads(request.prompt)
            labels = self.choose(data["question"], data["candidates"])
            text = json.dumps({"acceptable": labels})
            reply = RawReply(text=text, stop_reason="end_turn", input_tokens=10, output_tokens=10)
            yield BatchItem(key, reply, None)

    def codex(self, prompt: str) -> str:
        lines = []
        for line in prompt.splitlines():
            if line.startswith('{"id"'):
                item = json.loads(line)
                labels = self.choose(item["data"]["question"], item["data"]["candidates"])
                lines.append(json.dumps({"id": item["id"], "acceptable": labels}))
        return "\n".join(lines)


def petrol(question: str, candidates: list[dict]) -> list[str]:
    return [c["label"] for c in candidates if "pétrole" in c["text"]]


def petrol_and_one_more(question: str, candidates: list[dict]) -> list[str]:
    extra = next(c["label"] for c in candidates if "pétrole" not in c["text"])
    extra_wanted = [extra] if "gazeux" in question else []
    return petrol(question, candidates) + extra_wanted


def test_a_question_stays_only_if_both_vendors_name_the_gold_article_alone(tmp_path):
    kept, rejected = question("q1", "liquides"), question("q2", "gazeux")
    control = question("q3", "gazeux", reference="")
    annotations = annotations_for(kept, rejected)
    claude, gpt = Answering(petrol), Answering(petrol_and_one_more)
    llm = LLM(
        mode="live",
        ledger=SpendLedger(tmp_path / "spend.sqlite"),
        records=RecordStore(tmp_path / "records.sqlite", None),
        transport=claude,
    )
    codex = CodexClient(RecordStore(tmp_path / "codex.sqlite", None), gpt.codex)
    asked = [kept, rejected, control]
    items = masking.uniqueness_items(asked, annotations, CORPUS, seed="s")

    result = masking.check_uniqueness(items, llm, codex, poll_seconds=0)

    assert result.kept == {"q1": True, "q2": False, "q3": False}
    assert len(items[0].candidates) == 10
    assert all(len(c.text) <= 1500 for c in items[0].candidates)
    written = masking.masked_dataset(asked, annotations, result.kept)
    assert [m.qid for m in written] == ["q1"]


def test_the_written_file_starts_with_our_canary_and_opens_without_it(tmp_path):
    path = tmp_path / "data" / "bench" / "fiscalqa_masked.jsonl"
    record = masking.mask_question(question("q1", "liquides"), {})
    subprocess.run(["git", "-C", str(tmp_path), "init", "-q"], check=True)
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.test"]
    commit = ["git", "-C", str(tmp_path), *identity, "commit", "-q", "--allow-empty", "-m", "s"]
    subprocess.run(commit, check=True)

    masking.write_dataset(path, [record])

    first = json.loads(path.read_text().splitlines()[0])
    assert masking.CANARY_GUID in first["canary"]
    assert open_masked_set("check", root=tmp_path) == [record]
