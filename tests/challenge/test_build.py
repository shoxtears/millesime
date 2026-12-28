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
    Ranked,
    build,
    destinations,
    dry_run,
    load_candidates,
    load_rejected,
    publish,
    writer_request,
)
from millesime.challenge.checks import Claimed, Draft, Fault, Reading, agrees, gold_of
from millesime.challenge.select import Candidate, Corpus, select
from millesime.config import Settings
from millesime.evals.runs import CANARY_ID
from millesime.llm import LLM, BatchItem, LLMRequest, RawReply, RecordStore, SpendLedger

SENTENCE = "Toutefois, elle est réduite à 100 euros pour les anciens navires."
QUESTION = "Pour un navire ancien, quelle taxe était applicable au 2 mai 2012 ?"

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


def built(
    tmp_path: Path,
    answer: Answer,
    second: object = 100,
    limit_usd: float = 5.0,
    *,
    checked: bool = True,
):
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
        codex if checked else None,
        records,
        limit_usd=limit_usd,
        poll_seconds=0,
    )


def test_a_case_two_readers_confirm_fills_the_evaluation_part_first(tmp_path):
    result = built(tmp_path, replies())

    (case,) = result.cases["eval"]
    (gold,) = case.questions[0].propositions
    assert corpus().text(gold.version_id)[gold.span_start : gold.span_end] == SENTENCE
    assert (case.category, case.notes["kind"]) == ("implicit_date", "exception")
    assert case.case_id == "challenge_eval-exception-0001"
    assert not result.cases["dev"]
    assert "kept: eval" in result.reading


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

    assert not result.cases["eval"]
    assert result.counts["dropped"] == {reason: 1}
    assert f"dropped: {reason}" in result.reading


def rewording(second_question: str) -> Answer:
    """A writer whose first question carries no date."""
    confirmed = replies()

    def answer(request: LLMRequest) -> str:
        if request.model != WRITER:
            return confirmed(request)
        if "first_question" in request.prompt:
            return json.dumps(draft(question=second_question))
        return json.dumps(draft(question="Quelle taxe pour un navire ancien ?"))

    return answer


def test_a_fault_of_wording_gets_one_second_wording(tmp_path):
    result = built(tmp_path, rewording(QUESTION))

    assert result.cases["eval"][0].questions[0].prompt == QUESTION
    assert result.counts["first_wording_faults"] == {"date_not_in_question": 1}


def test_a_second_wording_that_fails_is_the_last(tmp_path):
    result = built(tmp_path, rewording("Quelle taxe pour un tel navire ?"))

    assert result.counts["dropped"] == {"date_not_in_question": 1}
    assert result.counts["second_wordings"] == 1


def test_the_write_stage_stops_before_the_readers(tmp_path):
    def answer(request: LLMRequest) -> str:
        assert request.model == WRITER
        return json.dumps(draft())

    result = built(tmp_path, answer, checked=False)

    assert result.counts["drafts"] == 1
    assert not result.cases["eval"]
    assert "not yet read" in result.reading


def test_a_reader_whose_first_claim_is_the_general_rule_does_not_agree():
    gold = gold_of(Draft.model_validate(draft()), candidate(), corpus())
    right = Claimed(version_id="a1-1", value="100", unit="EUR", quote=SENTENCE)
    general = right.model_copy(update={"value": "150", "quote": "La taxe est de 150 euros."})

    assert agrees(Reading(action="answer", claims=(right, general)), gold)
    assert not agrees(Reading(action="answer", claims=(general, right)), gold)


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
        ({"question": "Quelle taxe pour un navire ancien ?"}, "date_not_in_question"),
        (
            {"question": "Quelle taxe était applicable au 3 mai 2012 à un navire ancien ?"},
            "date_not_in_question",
        ),
        ({"action": "refuse", "propositions": []}, "refusal_not_due"),
    ],
)
def test_the_program_checks_a_draft(changes, reason):
    checked = Draft.model_validate(draft(**changes))

    with pytest.raises(Fault, match=reason):
        gold_of(checked, candidate(), corpus())


def test_a_date_that_says_who_is_covered_passes_beside_the_deciding_one():
    question = (
        "Un navire a été immatriculé avant le 1er janvier 2000. "
        "Quelle taxe était applicable au 2 mai 2012 ?"
    )

    assert gold_of(Draft.model_validate(draft(question=question)), candidate(), corpus())


def dated(question: str, on: str = "2012-05-02") -> Draft:
    (proposition,) = draft()["propositions"]
    return Draft.model_validate(draft(question=question, propositions=[proposition | {"on": on}]))


@pytest.mark.parametrize(
    ("question", "on"),
    [
        ("Quelle taxe au 1er mai 2012 pour un navire ancien ?", "2012-05-01"),
        ("Quelle taxe au 02/05/2012 pour un navire ancien ?", "2012-05-02"),
        ("AU 2\u00a0MAI\u202f2012, quelle taxe pour un navire ancien ?", "2012-05-02"),
        # Our own date reader cannot settle this one.
        ("Pour un navire immatriculé le 3 mars 2004, quelle taxe au 2 mai 2012 ?", "2012-05-02"),
    ],
)
def test_a_question_that_holds_the_gold_date_passes(question, on):
    assert gold_of(dated(question, on), candidate(), corpus())


@pytest.mark.parametrize(
    ("question", "on"),
    [
        ("Quelle taxe au 15 mai 2012 pour un navire ancien ?", "2012-05-05"),
        ("Quelle taxe au 15/05/2012 pour un navire ancien ?", "2012-05-05"),
        ("Quelle taxe en mai 2012 pour un navire ancien ?", "2012-05-01"),
    ],
)
def test_only_the_whole_gold_date_counts(question, on):
    with pytest.raises(Fault, match="date_not_in_question"):
        gold_of(dated(question, on), candidate(), corpus())


def test_propositions_of_two_dates_are_refused():
    (proposition,) = draft()["propositions"]
    checked = Draft.model_validate(
        draft(propositions=[proposition, proposition | {"on": "2012-05-03"}])
    )

    with pytest.raises(Fault, match="several_gold_dates"):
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


def test_the_dry_run_prices_every_claude_stage():
    lines = dry_run([candidate()] * 80, corpus())

    assert lines[0].startswith("80 candidates")
    assert [line.split(" (")[0] for line in lines[1:5]] == [
        "writer",
        "second wording",
        "blind answer",
        "shortcut",
    ]
    assert lines[-1].startswith("all stages: about ")
    assert writer_request(candidate()).model == WRITER


def test_a_trial_never_writes_the_dataset(tmp_path):
    settings = Settings(local_dir=tmp_path)
    result = built(tmp_path, replies())

    publish(result, settings, limit=12, checked=True)

    directory, report = destinations(settings, 12)
    assert directory.is_relative_to(tmp_path)
    assert report.is_relative_to(tmp_path)
    assert destinations(settings, None)[0] == Path("data/challenge")
    evaluation = (directory / "eval.jsonl").read_text("utf-8").splitlines()
    development = (directory / "dev.jsonl").read_text("utf-8").splitlines()
    assert json.loads(evaluation[0])["case_id"] == CANARY_ID
    assert evaluation[0] == development[0]
    assert (len(evaluation), len(development)) == (2, 1)
    assert "base embedder" in json.loads(report.read_text("utf-8"))["note"]
    assert "kept: eval" in (tmp_path / "challenge" / "read.txt").read_text("utf-8")


def test_candidates_are_read_in_order_up_to_the_limit(tmp_path):
    path = tmp_path / "candidates.jsonl"
    one = candidate()
    other = one.model_copy(update={"rank": 2, "date": date(2012, 1, 1)})
    path.write_text(f"{one.model_dump_json()}\n{other.model_dump_json()}\n", "utf-8")

    assert load_candidates(path, None) == [one, other]
    assert load_candidates(path, 1) == [one]


def several(tmp_path: Path, rejected: frozenset[Ranked] = frozenset()):
    """Fourteen candidates that all pass, one more than the evaluation part takes."""
    records = RecordStore(tmp_path / "records.sqlite", None)
    llm = LLM(
        mode="live",
        ledger=SpendLedger(tmp_path / "spend.sqlite"),
        records=records,
        transport=FakeTransport(replies()),
    )
    codex = CodexClient(RecordStore(tmp_path / "codex.sqlite", None), gpt(100))
    one = candidate()
    return build(
        [one.model_copy(update={"rank": rank}) for rank in range(1, 15)],
        corpus(),
        llm,
        codex,
        records,
        rejected=rejected,
        limit_usd=50.0,
        poll_seconds=0,
    )


def test_a_rejected_candidate_is_replaced_by_the_next_that_passed(tmp_path):
    before = several(tmp_path)
    after = several(tmp_path, frozenset({("exception", 2)}))

    assert [len(before.cases[p]) for p in ("eval", "dev")] == [12, 2]
    assert [len(after.cases[p]) for p in ("eval", "dev")] == [12, 1]
    assert after.counts["dropped"] == {"rejected_in_review": 1}
    assert after.counts["drafts"] == before.counts["drafts"]
    assert "article 1 (CGI): dropped: rejected_in_review" in after.reading
    assert "== exception 13, article 1 (CGI): kept: eval" in after.reading


def rejection(article: str) -> str:
    return json.dumps([{"kind": "exception", "rank": 1, "article": article, "reason": "Two."}])


def test_a_list_that_names_another_article_is_refused(tmp_path):
    path = tmp_path / "rejected.json"
    one = candidate().model_copy(update={"rank": 1})
    path.write_text(rejection(one.passages[0].num), "utf-8")
    assert load_rejected(path, [one]) == {("exception", 1)}

    path.write_text(rejection("999"), "utf-8")
    with pytest.raises(ValueError, match="999"):
        load_rejected(path, [one])


@pytest.mark.parametrize("content", [None, "", "[]"])
def test_an_empty_or_missing_list_rejects_nothing(tmp_path, content):
    path = tmp_path / "rejected.json"
    if content is not None:
        path.write_text(content, "utf-8")

    assert not load_rejected(path, [candidate()])
