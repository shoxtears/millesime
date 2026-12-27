import json
import subprocess
from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from millesime.bench.generate import (
    Candidate,
    Failure,
    Source,
    build_gold,
    candidate_records,
    candidates_dir,
    failures_path,
    generate,
    main_run,
    read_table,
    rewrite_requests,
    rewrite_run,
    wording_request,
)
from millesime.bench.splits import Quotas, SplitQuota, SplitRow, SplitTable, draw, write
from millesime.config import Settings
from millesime.data.corpus import RawVersion
from millesime.llm import LLM, BatchItem, LLMRequest, RawReply, RecordStore, SpendLedger

COMMIT = "0" * 40
CGI = "LEGITEXT000006069577"
CATEGORIES = [
    "explicit_twin",
    "implicit_date",
    "comparison",
    "refusal",
    "outside_corpus",
    "dateless",
]
QUOTA = SplitQuota(
    explicit_twin=2, implicit_date=2, comparison=2, refusal=2, outside_corpus=1, dateless=1
)
QUOTAS = Quotas(dev=QUOTA, calibration=QUOTA, test=QUOTA)


def version(
    cid: str,
    number: int,
    text: str,
    start: date,
    end: date = date(2999, 1, 1),
    nota: str = "",
) -> RawVersion:
    return RawVersion(
        version_id=f"{cid}-{number}",
        cid=cid,
        num=str(100 + int("".join(c for c in cid if c.isdigit()) or "0")),
        status="VIGUEUR",
        html=f"<p>Pour les actes du greffe {cid} :</p><p>{text}</p>",
        text=text,
        nota=nota,
        start=start,
        end=end,
        version_no=Decimal(number),
        code_id=CGI,
        section_path="Livre premier > Enregistrement",
    )


def changing(cid: str, nota: str = "") -> list[RawVersion]:
    body = f"Le droit {cid} frappant les actes {cid} déposés au greffe {cid} est fixé à {{}} net."
    return [
        version(cid, 1, body.format("3 %"), date(1990, 1, 1), date(2005, 3, 1), nota),
        version(cid, 2, body.format("4 %"), date(2005, 3, 1), nota=nota),
    ]


def corpus() -> list[RawVersion]:
    versions = [v for n in range(30) for v in changing(f"eligible{n:02}")]
    for n in range(30, 36):
        versions += changing(f"noted{n}", nota="Applicable aux exercices clos.")
    for n in range(40, 48):
        text = " ".join(f"gone{n}w{i}" for i in range(60))
        versions.append(version(f"gone{n}", 1, text, date(1975, 1, 1), date(2001, 1, 1)))
    return versions


@pytest.fixture(scope="module")
def table() -> SplitTable:
    return draw(COMMIT, corpus(), QUOTAS, fiscal_cids=frozenset())


@pytest.fixture(scope="module")
def source() -> Source:
    return Source(corpus(), COMMIT, fiscal_cids=frozenset())


def rows(table: SplitTable, category: str) -> list[SplitRow]:
    return [r for r in table.rows if r.split == "dev" and r.category == category]


Answer = Callable[[LLMRequest], str]


class FakeTransport:
    def __init__(self, answer: Answer) -> None:
        self.answer = answer
        self.batches: dict[str, dict[str, LLMRequest]] = {}

    def _reply(self, request: LLMRequest) -> RawReply:
        return RawReply(
            text=self.answer(request), stop_reason="end_turn", input_tokens=9, output_tokens=9
        )

    def send(self, request: LLMRequest, *, timeout: float) -> RawReply:
        return self._reply(request)

    def submit_batch(self, requests: Mapping[str, LLMRequest]) -> str:
        self.batches["b"] = dict(requests)
        return "b"

    def batch_ended(self, batch_id: str) -> bool:
        return True

    def batch_results(self, batch_id: str) -> Iterable[BatchItem]:
        for key, request in self.batches[batch_id].items():
            yield BatchItem(custom_id=key, reply=self._reply(request), error=None)


def fake_llm(tmp_path: Path, answer: Answer) -> LLM:
    return LLM(
        mode="live",
        ledger=SpendLedger(tmp_path / "spend.sqlite"),
        records=RecordStore(tmp_path / "records.sqlite", None),
        transport=FakeTransport(answer),
    )


def reply(question: str, *, usable: bool = True) -> Answer:
    text = json.dumps({"usable": usable, "reason": "ok", "question": question})
    return lambda _: text


def test_gold_is_computed_without_a_model(
    table: SplitTable, source: Source, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("gold must not use a model")

    for name in ("call", "map", "batch"):
        monkeypatch.setattr(LLM, name, forbidden)

    gold = build_gold(rows(table, "comparison")[0], source)

    old, new = gold.case.questions[0].propositions
    assert (old.value, new.value) == ("3", "4")
    assert old.unit.value == "%"
    assert "[MONTANT]" in old.subject
    assert "3 %" not in old.subject
    assert old.condition.startswith("Pour les actes du greffe")
    assert old.span.count("3 %") == 1
    assert gold.case.questions[0].prompt == ""


def test_twin_dates_have_different_gold(table: SplitTable, source: Source) -> None:
    row = rows(table, "explicit_twin")[0]

    first, second = build_gold(row, source).case.questions

    (old,), (new,) = first.propositions, second.propositions
    assert (old.on, new.on) == (row.old_date, row.new_date)
    assert (old.value, new.value) == ("3", "4")
    assert old.version_id != new.version_id


def test_implicit_dateless_and_refusal_gold(table: SplitTable, source: Source) -> None:
    implicit = build_gold(rows(table, "implicit_date")[0], source)
    (proposition,) = implicit.case.questions[0].propositions
    assert {p.date for p in implicit.phrases} == {proposition.on}

    dateless = build_gold(rows(table, "dateless")[0], source)
    assert (dateless.case.questions[0].action, dateless.case.questions[0].propositions) == (
        "ask",
        (),
    )
    assert dateless.phrases == ()

    refusal = build_gold(rows(table, "refusal")[0], source)
    assert refusal.case.questions[0].action == "refuse"
    assert refusal.case.notes["refusal_kind"] in ("a", "c")


def test_same_seed_same_requests(table: SplitTable) -> None:
    def keys() -> list[str]:
        source = Source(corpus(), COMMIT, fiscal_cids=frozenset())
        records = candidate_records(table, source, "dev", limit=3, per_category=True)
        return [wording_request(r, source).key() for r in records if r.skipped is None]

    first = keys()

    assert first == keys()
    assert len(first) == len(set(first))


def test_candidates_come_in_rank_order(table: SplitTable, source: Source) -> None:
    records = candidate_records(table, source, "dev", limit=2, per_category=True)

    ranks: dict[str, list[int]] = {}
    for record in records:
        ranks.setdefault(record.group, []).append(record.rank)
    assert sorted(ranks) == sorted(CATEGORIES)
    assert all(found == sorted(found) and found[0] == 1 for found in ranks.values())
    assert len(candidate_records(table, source, "dev", limit=7, per_category=False)) == 7


def answered(
    tmp_path: Path, table: SplitTable, source: Source, category: str, answer: Answer
) -> tuple:
    row = rows(table, category)[0]
    record = build_gold(row, source)
    (candidate,) = generate([record], fake_llm(tmp_path, answer), source)
    return record, candidate


def test_phrase_is_in_the_question(tmp_path: Path, table: SplitTable, source: Source) -> None:
    record = build_gold(rows(table, "implicit_date")[0], source)
    phrase = record.phrases[-1].text
    question = f"Quel est le taux du droit de greffe, {phrase} ?"

    (kept,) = generate([record], fake_llm(tmp_path, reply(question)), source)

    assert kept.rejected is None
    assert kept.case is not None
    assert phrase in kept.case.questions[0].prompt


@pytest.mark.parametrize(
    ("question", "reason"),
    [
        ("Quel est le taux du droit de greffe ?", "date_expression"),
        ("Quel est le taux du droit de greffe {DATE} ?", "date_expression"),
    ],
)
def test_a_reworded_phrase_is_rejected(
    tmp_path: Path, table: SplitTable, source: Source, question: str, reason: str
) -> None:
    _, candidate = answered(tmp_path, table, source, "implicit_date", reply(question))

    assert candidate.rejected == reason
    assert candidate.case is None


def test_twin_renders_one_template_on_two_dates(
    tmp_path: Path, table: SplitTable, source: Source
) -> None:
    record, candidate = answered(
        tmp_path, table, source, "explicit_twin", reply("Quel était le taux du droit {DATE} ?")
    )

    assert candidate.rejected is None
    first, second = (q.prompt for q in candidate.case.questions)
    for prompt, phrase in zip((first, second), record.phrases, strict=True):
        assert prompt == f"Quel était le taux du droit {phrase.text} ?"


@pytest.mark.parametrize(
    ("category", "question", "reason"),
    [
        ("explicit_twin", "Quel taux de 4 % s'applique {DATE} ?", "gold_amount"),
        ("explicit_twin", "Le taux de trois pour cent valait-il {DATE} ?", "gold_amount"),
        ("explicit_twin", "Quel taux prévoit l'article 101 {DATE} ?", "article_reference"),
        ("explicit_twin", "Quel taux prévoit la loi n° 90-1 {DATE} ?", "article_reference"),
        ("explicit_twin", "Quel est le taux actuellement, {DATE} ?", "time_hint"),
        ("explicit_twin", "Quel taux {DATE} et en 2001 ?", "other_date"),
        ("comparison", "Comment le taux a-t-il évolué {DATE_1} ?", "date_expression"),
        ("dateless", "Quel est le taux en vigueur ?", "time_hint"),
        ("dateless", "Quel est le taux {DATE} ?", "date_expression"),
        ("refusal", "Quel taux est prévu {DATE} ?", "article_not_named"),
    ],
)
def test_bad_wording_is_rejected(
    tmp_path: Path,
    table: SplitTable,
    source: Source,
    category: str,
    question: str,
    reason: str,
) -> None:
    _, candidate = answered(tmp_path, table, source, category, reply(question))

    assert candidate.rejected == reason


def test_a_named_refusal_names_its_article(
    tmp_path: Path, table: SplitTable, source: Source
) -> None:
    row = rows(table, "refusal")[0]
    question = f"Quel taux prévoit l'article {row.num} du CGI {{DATE}} ?"

    _, candidate = answered(tmp_path, table, source, "refusal", reply(question))

    assert candidate.rejected is None


@pytest.mark.parametrize("suffix", [" bis", " A", "-1"])
def test_a_neighbouring_article_is_not_the_named_one(
    tmp_path: Path, table: SplitTable, source: Source, suffix: str
) -> None:
    row = rows(table, "refusal")[0]
    question = f"Quel taux prévoit l'article {row.num}{suffix} du CGI {{DATE}} ?"

    _, candidate = answered(tmp_path, table, source, "refusal", reply(question))

    assert candidate.rejected == "article_not_named"


def test_unusable_and_broken_replies_are_recorded(
    tmp_path: Path, table: SplitTable, source: Source
) -> None:
    _, unusable = answered(tmp_path, table, source, "comparison", reply("", usable=False))
    _, broken = answered(tmp_path, table, source, "dateless", lambda _: "non")

    assert (unusable.rejected, broken.rejected) == ("unusable", "invalid_reply")
    assert unusable.wording is not None


def test_a_run_writes_one_line_per_candidate(tmp_path: Path, table: SplitTable) -> None:
    write(table, tmp_path / "splits", {})
    loaded = read_table(tmp_path / "splits")
    assert loaded.rows == table.rows

    source = Source(corpus(), loaded.protocol_commit, fiscal_cids=frozenset())
    path = main_run(
        loaded,
        source,
        fake_llm(tmp_path, reply("", usable=False)),
        "dev",
        limit=2,
        per_category=True,
        out_dir=tmp_path / "candidates",
    )

    lines = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    assert path.name == "dev.jsonl"
    assert len(lines) == len(candidate_records(loaded, source, "dev", limit=2, per_category=True))
    assert all(line["rejected"] for line in lines)
    assert all(line["request_key"] for line in lines if line["gold"])


def test_the_strata_of_the_split_table_reach_the_notes(table: SplitTable, source: Source) -> None:
    twin = rows(table, "explicit_twin")[0]
    refused = rows(table, "refusal")[0]

    notes = build_gold(twin, source).case.notes
    assert notes["clean"] == "true"
    assert notes["change_kind"] == twin.change_kind == "amount"
    assert build_gold(refused, source).case.notes["refusal_kind"] == refused.refusal_kind != ""


def test_closed_splits_are_written_outside_the_development_tree() -> None:
    settings = Settings.load()

    assert candidates_dir("dev", settings) == Path("data/bench/candidates")
    for split in ("calibration", "test"):
        assert candidates_dir(split, settings) == settings.local_dir / "bench" / "candidates"


@pytest.mark.parametrize(("split", "logged"), [("test", 1), ("calibration", 0)])
def test_a_run_on_the_test_split_is_logged_and_prints_counts_only(
    tmp_path: Path,
    table: SplitTable,
    source: Source,
    capsys: pytest.CaptureFixture[str],
    split: str,
    logged: int,
) -> None:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.test"]
    for args in (["init", "-q"], ["commit", "-q", "--allow-empty", "-m", "start"]):
        subprocess.run(["git", "-C", str(tmp_path), *identity, *args], check=True)

    main_run(
        table,
        source,
        fake_llm(tmp_path, reply("Quel était le taux secret {DATE} ?")),
        split,
        limit=1,
        per_category=True,
        out_dir=tmp_path / "out",
        root=tmp_path,
    )

    log = tmp_path / "runs" / "test_access.log"
    entries = log.read_text().splitlines() if log.exists() else []
    assert len(entries) == logged
    if entries:
        entry = json.loads(entries[0])
        assert (entry["name"], entry["reason"]) == ("test", "wording generation")
    printed = capsys.readouterr().out
    assert "secret" not in printed
    assert all(line.split()[-1].isdigit() for line in printed.splitlines())


RIVAL = "Le droit des navires est fixé à 4 % ou à 7 % selon le port."


def failed_first(
    directory: Path,
    table: SplitTable,
    source: Source,
    fault: str = "claude:rival_same_amount",
    split: str = "dev",
) -> Candidate:
    """A candidate file with one worded twin, and the failures file validation left for it."""
    _, candidate = answered(
        directory, table, source, "explicit_twin", reply("Quel est le taux secret {DATE} ?")
    )
    assert candidate.case is not None
    (directory / f"{split}.jsonl").write_text(f"{candidate.model_dump_json()}\n", "utf-8")
    failure = Failure(
        case_id=candidate.case.case_id,
        fault=fault,
        questions=tuple(q.prompt for q in candidate.case.questions),
        rivals=(RIVAL,) if "rival" in fault else (),
    )
    failures_path(directory, split).write_text(f"{failure.model_dump_json()}\n", "utf-8")
    return candidate


def lines(path: Path) -> list[Candidate]:
    return [Candidate.model_validate_json(line) for line in path.read_text("utf-8").splitlines()]


def test_a_second_wording_keeps_the_gold_and_is_appended(
    tmp_path: Path, table: SplitTable, source: Source
) -> None:
    first = failed_first(tmp_path, table, source)
    sent: list[LLMRequest] = []

    def answer(request: LLMRequest) -> str:
        sent.append(request)
        return reply("Quel taux frappe les actes déposés {DATE} ?")(request)

    rewrite_run(tmp_path, "dev", fake_llm(tmp_path / "second", answer))

    old, new = lines(tmp_path / "dev.jsonl")
    assert old == first
    assert (new.attempt, new.first_fault) == (2, "claude:rival_same_amount")
    assert new.gold == first.gold
    assert new.case is not None
    assert first.case is not None
    assert (new.case.case_id, new.rank) == (first.case.case_id, first.rank)
    assert (first.case.notes["wording"], new.case.notes["wording"]) == ("1", "2")
    (request,) = sent
    assert first.gold is not None
    assert wording_request(first.gold, source).prompt in request.prompt
    assert "Quel est le taux secret {DATE} ?" in request.prompt
    assert "what sets the target provision apart" in request.prompt
    rival = request.prompt[request.prompt.index("Le droit des navires") :]
    assert "[MONTANT]" in rival
    assert "7 %" in rival
    assert "3 %" not in request.prompt
    assert "4 %" not in request.prompt


@pytest.mark.parametrize(
    "fault",
    ["generator:gold_amount", "script:law_number", "gpt:not_gold", "gpt:rival_gold_not_named"],
)
def test_every_fault_of_a_wording_has_its_sentence(
    tmp_path: Path, table: SplitTable, source: Source, fault: str
) -> None:
    first = failed_first(tmp_path, table, source, fault)
    assert first.gold is not None

    (request,) = rewrite_requests(tmp_path, "dev")

    added = request.prompt.removeprefix(wording_request(first.gold, source).prompt)
    assert "Problem: " in added


def test_the_checks_apply_to_a_second_wording_and_it_is_not_reworded_again(
    tmp_path: Path, table: SplitTable, source: Source
) -> None:
    failed_first(tmp_path, table, source)
    rewrite_run(tmp_path, "dev", fake_llm(tmp_path / "second", reply("Vaut-il 4 % {DATE} ?")))

    rewrite_run(tmp_path, "dev", fake_llm(tmp_path / "third", reply("Quel taux {DATE} ?")))

    _, new = lines(tmp_path / "dev.jsonl")
    assert (new.attempt, new.rejected, new.case) == (2, "gold_amount", None)


@pytest.mark.parametrize(("split", "shown"), [("dev", True), ("calibration", False)])
def test_a_dry_rewrite_sends_nothing_and_shows_questions_of_dev_only(
    tmp_path: Path,
    table: SplitTable,
    source: Source,
    capsys: pytest.CaptureFixture[str],
    split: str,
    shown: bool,
) -> None:
    failed_first(tmp_path, table, source, split=split)
    before = (tmp_path / f"{split}.jsonl").read_bytes()
    capsys.readouterr()

    rewrite_run(tmp_path, split, None)

    printed = capsys.readouterr().out
    assert ("secret" in printed) == shown
    assert "claude:rival_same_amount 1" in printed
    assert (tmp_path / f"{split}.jsonl").read_bytes() == before


def test_a_rewrite_of_the_test_split_is_logged_and_prints_counts_only(
    tmp_path: Path, table: SplitTable, source: Source, capsys: pytest.CaptureFixture[str]
) -> None:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.test"]
    for args in (["init", "-q"], ["commit", "-q", "--allow-empty", "-m", "start"]):
        subprocess.run(["git", "-C", str(tmp_path), *identity, *args], check=True)
    failed_first(tmp_path, table, source, split="test")
    capsys.readouterr()

    rewrite_run(
        tmp_path,
        "test",
        fake_llm(tmp_path / "second", reply("Quel taux secret {DATE} ?")),
        root=tmp_path,
    )

    (entry,) = (tmp_path / "runs" / "test_access.log").read_text().splitlines()
    assert json.loads(entry)["reason"] == "wording rewrite"
    assert "secret" not in capsys.readouterr().out


def phrase_kinds(sent: list[LLMRequest]) -> list[str]:
    return [r.prompt.split("Date expressions to choose from:\n- ")[1].split("\n")[0] for r in sent]


def refusing(times: int, sent: list[LLMRequest]) -> Answer:
    """Unusable `times` times, then the first expression offered."""

    def answer(request: LLMRequest) -> str:
        sent.append(request)
        offered = phrase_kinds([request])[0]
        usable = len(sent) > times
        return reply(f"Quel est le taux du droit, {offered} ?" if usable else "", usable=usable)(
            request
        )

    return answer


def test_an_unusable_implicit_date_is_asked_with_the_next_kind_of_phrase(
    tmp_path: Path, table: SplitTable, source: Source
) -> None:
    record = build_gold(rows(table, "implicit_date")[0], source)
    sent: list[LLMRequest] = []

    (candidate,) = generate([record], fake_llm(tmp_path, refusing(2, sent)), source)

    assert candidate.rejected is None
    assert candidate.attempt == 1
    assert candidate.gold is not None
    assert candidate.case is not None
    assert candidate.request_key == sent[-1].key()
    kinds = [record.phrases[0].kind, *(phrases[0].kind for phrases in record.fallbacks)]
    assert len(set(kinds)) == 3
    assert candidate.gold.phrases[0].kind == kinds[2]
    assert candidate.case.notes["date_kind"] == kinds[2]
    assert phrase_kinds(sent) == [p[0].text for p in (record.phrases, *record.fallbacks)]


@pytest.mark.parametrize(("category", "asked"), [("implicit_date", 3), ("comparison", 1)])
def test_only_an_implicit_date_is_asked_again_and_three_times_at_most(
    tmp_path: Path, table: SplitTable, source: Source, category: str, asked: int
) -> None:
    record = build_gold(rows(table, category)[0], source)
    sent: list[LLMRequest] = []

    def answer(request: LLMRequest) -> str:
        sent.append(request)
        return reply("", usable=False)(request)

    (candidate,) = generate([record], fake_llm(tmp_path, answer), source)

    assert candidate.rejected == "unusable"
    assert len(sent) == asked


def surrounded(before: int = 0, *, echo: bool = False) -> list[RawVersion]:
    """Articles whose amount stands between lines that say what it applies to.

    With `echo` a line repeats the other side's amount, which only the dateless pool allows.
    """
    versions: list[RawVersion] = []
    for old in corpus():
        other = "4 %" if "3 %" in old.text else "3 %"
        lines = [f"Ligne {n} du régime des barrages de l'article {old.cid}." for n in range(before)]
        lines += ["Le présent régime vise les barrages.", old.text]
        lines.append(f"Un abattement de {other} reste acquis." if echo else "Il reste acquis.")
        html = "".join(f"<p>{line}</p>" for line in lines)
        versions.append(replace(old, html=html, text=" ".join(lines)))
    return versions


@pytest.mark.parametrize(
    ("category", "echo", "line"),
    [
        ("explicit_twin", False, "Il reste acquis."),
        ("implicit_date", False, "Il reste acquis."),
        ("dateless", True, "Un abattement de [MONTANT] reste acquis."),
    ],
)
def test_the_surrounding_text_is_shown_with_every_gold_amount_masked(
    category: str, echo: bool, line: str
) -> None:
    versions = surrounded(echo=echo)
    drawn = draw(COMMIT, versions, QUOTAS, fiscal_cids=frozenset())
    source = Source(versions, COMMIT, fiscal_cids=frozenset())

    record = build_gold(rows(drawn, category)[0], source)
    prompt = wording_request(record, source).prompt

    assert "Surrounding text:" in prompt
    assert "vise les barrages" in prompt
    assert line in prompt
    assert "3 %" not in prompt
    assert "4 %" not in prompt
    assert "for understanding only" in prompt


def test_the_surrounding_text_is_cut_to_whole_lines_near_the_sentence() -> None:
    versions = surrounded(before=60)
    drawn = draw(COMMIT, versions, QUOTAS, fiscal_cids=frozenset())
    source = Source(versions, COMMIT, fiscal_cids=frozenset())

    record = build_gold(rows(drawn, "comparison")[0], source)

    for passage in record.passages:
        lines = passage.surrounding.split("\n")
        assert 1200 < len(passage.surrounding) <= 1500
        assert all(line.endswith(".") for line in lines)
        assert any(line.startswith("Ligne 59 ") for line in lines)
        assert not any(line.startswith("Ligne 0 ") for line in lines)


@pytest.mark.parametrize(
    ("intro", "question", "reason"),
    [
        (
            "Salaires payés pendant l\N{RIGHT SINGLE QUOTATION MARK}année en cours :",
            "pendant l'année en cours",
            None,
        ),
        ("Salaires payés cette année :", "pendant cette année", None),
        ("Salaires payés :", "pendant l'année en cours", "time_hint"),
        ("Salaires payés cette année :", "pendant l'année en cours", "time_hint"),
        ("Salaires payés actuellement :", "actuellement", "time_hint"),
    ],
)
def test_words_of_the_source_about_the_year_are_no_time_hint(
    tmp_path: Path,
    table: SplitTable,
    source: Source,
    intro: str,
    question: str,
    reason: str | None,
) -> None:
    record = build_gold(rows(table, "explicit_twin")[0], source)
    passages = tuple(p.model_copy(update={"intro": intro}) for p in record.passages)
    record = record.model_copy(update={"passages": passages})

    (candidate,) = generate(
        [record],
        fake_llm(tmp_path, reply(f"Quel taux frappe les salaires {question} {{DATE}} ?")),
        source,
    )

    assert candidate.rejected == reason


def test_the_reserve_categories_stop_at_a_little_over_their_quota(
    table: SplitTable, source: Source
) -> None:
    records = candidate_records(table, source, "dev", limit=None, per_category=True, needed=True)

    ranks = {g: [r.rank for r in records if r.group == g] for g in CATEGORIES}
    assert ranks["explicit_twin"] == [r.rank for r in rows(table, "explicit_twin")]
    assert len(ranks["refusal"]) == min(3, len(rows(table, "refusal")))
    assert len(ranks["dateless"]) <= 2
    assert len(ranks["outside_corpus"]) <= 2


def test_the_retries_of_a_batch_go_by_batch_too(
    tmp_path: Path, table: SplitTable, source: Source, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("millesime.bench.generate._BATCH_FROM", 1)
    record = build_gold(rows(table, "implicit_date")[0], source)
    sent: list[LLMRequest] = []
    transport = FakeTransport(refusing(2, sent))
    batches: list[int] = []
    submit = transport.submit_batch

    def submitted(requests: Mapping[str, LLMRequest]) -> str:
        batches.append(len(requests))
        return submit(requests)

    monkeypatch.setattr(transport, "submit_batch", submitted)
    llm = LLM(
        mode="live",
        ledger=SpendLedger(tmp_path / "spend.sqlite"),
        records=RecordStore(tmp_path / "records.sqlite", None),
        transport=transport,
    )

    generate([record], llm, source)

    assert batches == [1, 1, 1]


def test_a_date_expression_that_starts_with_a_digit_is_found(
    tmp_path: Path, table: SplitTable, source: Source
) -> None:
    record = build_gold(rows(table, "implicit_date")[0], source)
    text = "18 mois avant la cession, intervenue le 2 avril 2021"
    phrase = record.phrases[0].model_copy(update={"text": text})
    record = record.model_copy(update={"phrases": (phrase,)})

    (candidate,) = generate(
        [record], fake_llm(tmp_path, reply(f"Quel était le taux du droit, {text} ?")), source
    )

    assert candidate.rejected is None


@pytest.mark.parametrize(
    ("words", "reason"),
    [
        ("à verser au plus tard le 15 octobre", None),
        ("à verser au plus tard le 15/10/1998", "other_date"),
        ("à verser au 1998-10-15", "other_date"),
    ],
)
def test_a_day_of_every_year_is_part_of_the_rule_and_no_date(
    tmp_path: Path, table: SplitTable, source: Source, words: str, reason: str | None
) -> None:
    _, candidate = answered(
        tmp_path, table, source, "dateless", reply(f"Quel est l'acompte {words} ?")
    )

    assert candidate.rejected == reason
