import json
from collections.abc import Callable, Iterable, Mapping
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from test_select import exception

from millesime.bench.codex_cli import CodexClient, Runner
from millesime.challenge.build import (
    READER,
    WRITER,
    CostLimit,
    build,
    dry_run,
    load_candidates,
    write_cases,
    writer_request,
)
from millesime.challenge.checks import Draft, Fault, gold_of
from millesime.challenge.select import Candidate, Corpus, select
from millesime.evals.runs import CANARY_ID
from millesime.llm import LLM, BatchItem, LLMRequest, RawReply, RecordStore, SpendLedger

SENTENCE = "Toutefois, elle est réduite à 100 euros pour les anciens navires."
QUESTION = "Quelle taxe doit un propriétaire pour un navire ancien immatriculé en mai 2012 ?"

Answer = Callable[[LLMRequest], str]


class FakeTransport:
    def __init__(self, answer: Answer) -> None:
        self.answer = answer
        self.batches: dict[str, dict[str, LLMRequest]] = {}

    def submit_batch(self, requests: Mapping[str, LLMRequest]) -> str:
        name = str(len(self.batches))
        self.batches[name] = dict(requests)
        return name

    def batch_ended(self, batch_id: str) -> bool:
        return True

    def batch_results(self, batch_id: str) -> Iterable[BatchItem]:
        for key, request in self.batches[batch_id].items():
            reply = RawReply(
                text=self.answer(request), stop_reason="end_turn", input_tokens=9, output_tokens=9
            )
            yield BatchItem(custom_id=key, reply=reply, error=None)

    def send(self, request: LLMRequest, *, timeout: float) -> RawReply:
        raise AssertionError("everything goes in batches")


def corpus() -> Corpus:
    return Corpus([exception("a1", "navires")])


def candidate() -> Candidate:
    chosen, _ = select(corpus(), {"a1": "train"}, set())
    return chosen[0]


def draft(**changes: object) -> dict[str, Any]:
    proposition = {
        "version_id": "a1-1",
        "on": "2012-05-02",
        "value": "100",
        "unit": "EUR",
        "subject": "la taxe d'un navire ancien",
        "condition": "navire ancien",
        "span": SENTENCE,
    }
    reply = {
        "usable": True,
        "reason": "",
        "question": QUESTION,
        "action": "answer",
        "on": "2012-05-02",
        "why": "A reduced amount applies.",
        "propositions": [proposition],
    }
    return reply | changes


def claim(value: str) -> str:
    stated = {"version_id": "a1-1", "value": value, "unit": "EUR", "quote": SENTENCE}
    return json.dumps({"action": "answer", "claims": [stated]})


def replies(claude: str = "100", shorter: str = "150") -> Answer:
    def answer(request: LLMRequest) -> str:
        if request.model == WRITER:
            return json.dumps(draft())
        assert request.model == READER
        if request.stage == "challenge-shorter":
            return json.dumps({"value": shorter, "unit": "EUR", "quote": "q"})
        return claim(claude)

    return answer


def gpt(value: object) -> Runner:
    def run(prompt: str) -> str:
        sent = [json.loads(x) for x in prompt.splitlines() if x.startswith('{"id"')]
        stated = {"version_id": "a1-1", "value": value, "unit": "EUR", "quote": SENTENCE}
        return "\n".join(
            json.dumps({"id": item["id"], "action": "answer", "claims": [stated]}) for item in sent
        )

    return run


def built(tmp_path: Path, answer: Answer, second: object = 100, limit_usd: float = 5.0):
    records = RecordStore(tmp_path / "records.sqlite", None)
    llm = LLM(
        mode="live",
        ledger=SpendLedger(tmp_path / "spend.sqlite"),
        records=records,
        transport=FakeTransport(answer),
    )
    codex = CodexClient(RecordStore(tmp_path / "codex.sqlite", None), gpt(second))
    return build(
        [candidate()],
        corpus(),
        llm,
        codex,
        records,
        split="dev",
        limit_usd=limit_usd,
        poll_seconds=0,
    )


def test_a_case_two_readers_confirm_is_kept_with_its_offsets(tmp_path):
    (case,) = built(tmp_path, replies()).cases

    (gold,) = case.questions[0].propositions
    assert corpus().text(gold.version_id)[gold.span_start : gold.span_end] == SENTENCE
    assert (case.category, case.notes["kind"]) == ("implicit_date", "exception")
    assert case.case_id == "challenge_dev-exception-0001"


@pytest.mark.parametrize(
    ("claude", "second", "shorter", "reason"),
    [
        ("150", 100, "150", "claude_disagrees"),
        ("100", 150, "150", "gpt_disagrees"),
        ("100", 100, "100", "shortcut_gives_the_same"),
    ],
)
def test_a_case_is_dropped_with_its_reason(tmp_path, claude, second, shorter, reason):
    result = built(tmp_path, replies(claude, shorter), second)

    assert not result.cases
    assert result.counts["dropped"] == {reason: 1}


def test_the_report_holds_counts_only(tmp_path):
    counts = json.dumps(built(tmp_path, replies()).counts)

    assert "navire" not in counts


def test_nothing_is_sent_above_the_limit(tmp_path):
    with pytest.raises(CostLimit):
        built(tmp_path, lambda _: pytest.fail("sent"), limit_usd=0.001)


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"question": "La taxe d'un navire est-elle de 100 euros ?"}, "gold_amount"),
        ({"question": "Que dit l'article 1 pour un navire ancien ?"}, "article_reference"),
        (
            {"question": "Peut-on dire que la taxe sur les navires est de ce montant ?"},
            "copies_text",
        ),
        ({"action": "refuse", "propositions": []}, "refusal_not_due"),
    ],
)
def test_the_program_checks_a_draft(changes, reason):
    checked = Draft.model_validate(draft(**changes))

    with pytest.raises(Fault, match=reason):
        gold_of(checked, candidate(), corpus())


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"span": "Toutefois, elle est de 100 euros."}, "span"),
        ({"value": "90"}, "amount_not_in_span"),
        ({"on": "1999-05-02"}, "date_outside_version"),
        ({"version_id": "a2-1"}, "version_not_in_material"),
    ],
)
def test_the_program_checks_the_gold(changes, reason):
    (proposition,) = draft()["propositions"]
    checked = Draft.model_validate(draft(propositions=[proposition | changes]))

    with pytest.raises(Fault, match=reason):
        gold_of(checked, candidate(), corpus())


def test_the_dry_run_prices_the_writer_from_the_prompts():
    lines = dry_run([candidate()] * 180)

    assert "180 requests, from 10 prompts" in lines[0]
    assert "USD" in lines[1]
    assert writer_request(candidate()).model == WRITER


def test_both_files_carry_one_canary_and_cases_follow_it(tmp_path):
    case = built(tmp_path, replies()).cases[0]

    first = write_cases(tmp_path / "out", "dev", [case]).read_text("utf-8").splitlines()
    second = write_cases(tmp_path / "out", "eval", []).read_text("utf-8").splitlines()

    assert json.loads(first[0])["case_id"] == CANARY_ID
    assert first[0] == second[0]
    assert len(first) == 2


def test_candidates_are_read_by_part_in_order(tmp_path):
    path = tmp_path / "candidates.jsonl"
    one = candidate()
    other = one.model_copy(update={"part": "eval", "date": date(2012, 1, 1)})
    path.write_text(f"{one.model_dump_json()}\n{other.model_dump_json()}\n", "utf-8")

    assert load_candidates(path, "eval", None) == [other]
    assert load_candidates(path, one.part, 0) == []
