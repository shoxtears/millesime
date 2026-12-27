import hashlib
import json
import sys
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "agent"))

from agent_fakes import LINES, Articles

from millesime.agent.outcome import Outcome
from millesime.dates import AsOf
from millesime.evals import judge_check
from millesime.evals.cases import ClaimJudgement, Period, VersionFacts, score_case
from millesime.evals.judge import JUDGE_MODEL, JUDGE_PROMPT_VERSION
from millesime.evals.runs import RunManifest, write_run
from millesime.llm import BatchItem, RawReply
from millesime.quantities import Unit
from millesime.report.results import build_results
from millesime.report.tables import RENDERERS
from millesime.schema import Answer, BenchCase, Claim, GoldProposition, GoldQuestion

ON = date(2012, 3, 1)
TEXT = LINES["OLD900"]
RUN = "dev-run"


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("MILLESIME_LOCAL_DIR", str(tmp_path / ".local"))
    monkeypatch.setenv("MILLESIME_RECORDINGS_DIR", str(tmp_path / "recordings"))
    return tmp_path


def claim(condition, value="12"):
    return Claim(
        on=ON,
        version_id="OLD900",
        subject="taux",
        condition=condition,
        value=value,
        unit="%",
        quote=TEXT,
    )


def bench_case(number):
    proposition = GoldProposition(
        on=ON,
        cid="CID-900",
        version_id="OLD900",
        subject="taux",
        condition="jardins",
        value="12",
        unit=Unit.PERCENT,
        span=TEXT,
        span_start=0,
        span_end=len(TEXT),
    )
    question = GoldQuestion(
        question_id=f"dev{number}-q",
        prompt="Quel taux ?",
        action="answer",
        propositions=(proposition,),
    )
    return BenchCase(
        case_id=f"dev{number}",
        category="implicit_date",
        cid="CID-900",
        questions=(question,),
        notes={},
    )


def make_run(root, kinds, *, split="dev", name=RUN):
    """One case per kind. "plain": a passing gold claim. "extra": also a claim with another
    amount. "failed": the run's judge did not support the claim."""
    cases = [bench_case(n) for n in range(len(kinds))]
    path = root / "data/bench/dev.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(c.model_dump_json() + "\n" for c in cases))
    version = Articles().version("OLD900")
    assert version is not None
    facts = {
        "OLD900": VersionFacts(
            text=version.text,
            periods=(Period(valid_from=version.valid_from, valid_to=version.valid_to),),
        )
    }
    items = []
    for number, (kind, case) in enumerate(zip(kinds, cases, strict=True)):
        claims = [claim(f"cas {number}")]
        if kind == "extra":
            claims.append(claim(f"autre cas {number}", value="40"))
        answer = Answer(action="answer", claims=tuple(claims))
        question = case.questions[0].question_id
        judgements = [
            ClaimJudgement(claim_index=i, condition="consistent", supported=kind != "failed")
            for i in range(len(claims))
        ]
        outcome = Outcome(
            question="Quel taux ?",
            as_of=AsOf(kind="point", dates=(ON,), evidence=(), confidence=1, source="parser"),
            answer=answer,
            violations=(),
            hits=(),
            steps=(),
            cost_nanousd=0,
            latency_ms=0,
            stopped_by=None,
        )
        score = score_case({question: answer}, case, facts, {question: judgements})
        items.append(
            {
                "case_id": case.case_id,
                "category": case.category,
                "cost_nanousd": 0,
                "latency_ms": 0,
                "outcomes": {question: outcome.model_dump(mode="json")},
                "score": score.model_dump(mode="json"),
                "verdicts": [],
            }
        )
    manifest = RunManifest(
        run_id=name,
        created_at=datetime(2026, 8, 1, tzinfo=UTC),
        git_commit="0" * 40,
        git_dirty=False,
        dataset_sha256={"dev.jsonl": hashlib.sha256(path.read_bytes()).hexdigest()},
        arm="single_pass:fake",
        model_ids=("claude-haiku-5-5",),
        prompts_hash="p",
        seed=0,
        split=split,
        cost_nano_usd=0,
        latency_p50_s=0,
        latency_p95_s=0,
    )
    write_run(manifest, items, root=root)
    return f"runs/{name}"


def main(root, *argv, transport=None):
    judge_check.main(list(argv), root=root, store=Articles(), transport=transport)


def sheet(root, run, *extra, size=4, out=".local/judge/sheet.jsonl"):
    main(root, "sheet", "--runs", run, *extra, "--size", str(size), "--out", out)
    rows = [json.loads(line) for line in (root / out).read_text().split("\n") if line]
    key = json.loads((root / out).with_name(Path(out).stem + ".key.json").read_text())
    return rows, key


class Judge:
    """Answers each prompt by the condition of its claim; consistent and supported otherwise."""

    def __init__(self, verdicts=None):
        self.verdicts = verdicts or {}
        self.requests = []
        self._open = {}

    def send(self, request, *, timeout):
        raise AssertionError("the judge runs as a batch")

    def submit_batch(self, requests):
        batch_id = f"batch-{len(self._open)}"
        self._open[batch_id] = dict(requests)
        return batch_id

    def batch_ended(self, batch_id):
        return True

    def batch_results(self, batch_id):
        for custom_id, request in self._open[batch_id].items():
            self.requests.append(request)
            shown = json.loads(request.prompt.split("\n\n")[0].removeprefix("Affirmation : "))
            condition, supported = self.verdicts.get(shown["condition"], ("consistent", True))
            text = json.dumps({"condition": condition, "supported": supported, "reason": "r"})
            yield BatchItem(
                custom_id,
                RawReply(text=text, stop_reason="end_turn", input_tokens=10, output_tokens=5),
                None,
            )


def label(root, rows, labels=None):
    labels = labels or {}
    lines = []
    for row in rows:
        condition, supported = labels.get(row["claim"]["condition"], ("consistent", True))
        lines.append({**row, "condition": condition, "supported": supported})
    path = root / ".local/judge/labels.jsonl"
    path.write_text("".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines))


def score(root, transport, *extra):
    main(
        root,
        "score",
        "--labels",
        ".local/judge/labels.jsonl",
        "--labelled-by",
        "a test script",
        *extra,
        transport=transport,
    )


def report(root):
    return json.loads((root / "reports/judge.json").read_text())


def test_the_sheet_shows_what_the_judge_sees_and_nothing_else(root, capsys):
    run = make_run(root, ["plain", "failed"])

    rows, key = sheet(root, run, size=2)

    assert set(rows[0]) == {"id", "claim", "facts", "text", "condition", "supported", "note"}
    assert rows[0]["text"] == TEXT
    assert "version_id" not in rows[0]["claim"]
    assert rows[0]["facts"][0]["value"] == "12"
    assert rows[0]["condition"] == rows[0]["supported"] == ""
    written = (root / ".local/judge/sheet.jsonl").read_text()
    assert not any(word in written for word in (RUN, "single_pass", "hard", "verdict", "dev0"))
    assert {entry["stratum"] for entry in key["items"]} == {"hard", "other"}
    assert key["items"][0]["sources"][0]["run"] == RUN
    assert "no verdict of the judge" in capsys.readouterr().out


def test_half_of_the_draw_is_hard_and_a_short_stratum_is_filled(root):
    run = make_run(root, ["plain"] * 6 + ["extra"] + ["failed"] * 4)

    _, key = sheet(root, run, size=6)
    strata = [entry["stratum"] for entry in key["items"]]
    assert (strata.count("hard"), strata.count("other")) == (3, 3)

    _, key = sheet(root, run, size=11)
    strata = [entry["stratum"] for entry in key["items"]]
    # Hard: the extra claim and the four failed cases. The other stratum gives the rest.
    assert (strata.count("hard"), strata.count("other")) == (5, 6)


def test_the_same_prompt_counts_once_and_the_seed_fixes_the_draw(root):
    run = make_run(root, ["plain"] * 6)
    again = make_run(root, ["plain"] * 6, name="dev-again")

    first, key = sheet(root, run, size=3)
    second, _ = sheet(root, run, size=3, out=".local/judge/second.jsonl")
    both, key = sheet(root, run, again, size=6)

    assert first == second
    assert len({row["id"] for row in both}) == 6
    assert all(len(entry["sources"]) == 2 for entry in key["items"])
    with pytest.raises(SystemExit, match="only 6"):
        sheet(root, run, again, size=7)


def test_a_run_of_another_split_is_refused(root):
    run = make_run(root, ["plain"], split="calibration")

    with pytest.raises(SystemExit, match="dev runs only"):
        sheet(root, run, size=1)


@pytest.mark.parametrize(
    ("spoil", "message"),
    [
        (lambda lines: lines[:-1], "missing"),
        (lambda lines: [*lines, lines[0]], "twice"),
        (lambda lines: [*lines, {**lines[0], "id": "nobody"}], "unknown"),
        (lambda lines: [{**lines[0], "condition": "maybe"}, *lines[1:]], "line 1"),
        (lambda lines: [{**lines[0], "supported": "true"}, *lines[1:]], "line 1"),
    ],
)
def test_labels_that_do_not_match_the_sheet_are_refused(root, spoil, message):
    rows, _ = sheet(root, make_run(root, ["plain"] * 4))
    label(root, rows)
    path = root / ".local/judge/labels.jsonl"
    lines = [json.loads(line) for line in path.read_text().split("\n") if line]
    path.write_text("".join(json.dumps(line) + "\n" for line in spoil(lines)))
    transport = Judge()

    with pytest.raises(SystemExit, match=message):
        score(root, transport, "--live")

    assert not transport.requests


def test_nothing_new_is_paid_without_live(root, capsys):
    rows, _ = sheet(root, make_run(root, ["plain"] * 4))
    label(root, rows)
    transport = Judge()

    score(root, transport, "--dry-run")
    assert "4 new calls" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="--live"):
        score(root, transport)
    assert not transport.requests

    score(root, transport, "--live")
    capsys.readouterr()
    score(root, None)
    assert len(transport.requests) == 4
    score(root, None, "--dry-run")
    assert "0 new calls" in capsys.readouterr().out


def test_agreement_and_kappa_match_the_figures_worked_by_hand(root):
    rows, _ = sheet(root, make_run(root, ["plain"] * 10), size=10)
    # Of 10: 6 both pass, 2 both reject, 1 judge says missing, 1 label says missing.
    verdicts = {f"cas {n}": ("contradicts", False) for n in (6, 7)}
    labels = dict(verdicts)
    verdicts["cas 8"] = ("missing", True)
    labels["cas 9"] = ("missing", True)
    label(root, rows, labels)

    with pytest.raises(SystemExit, match="change the prompt on dev"):
        score(root, Judge(verdicts), "--live")

    whole = report(root)
    (found,) = whole["labellers"]
    assert (whole["labelled"], found["agreed"]) == (10, 8)
    assert whole["between_labellers"] is None
    # Both sides: 7 pass, 2 reject, 1 missing. Chance 0.54, so (0.8 - 0.54) / 0.46.
    assert found["cohen_kappa"] == pytest.approx(13 / 23)
    # Seven of ten labels are one class: kappa is informative and nothing explains it away.
    assert "carries no information" not in rendered(root)[1]
    assert found["condition"] == {"agreed": 8, "cohen_kappa": pytest.approx(13 / 23)}
    assert found["supported"] == {"agreed": 10, "cohen_kappa": 1.0}
    # Passes: 7 of 10 on each side. Chance 0.58.
    assert found["passes"] == {"agreed": 8, "cohen_kappa": pytest.approx(11 / 21)}
    assert found["labelled_by"] == "a test script"
    assert (whole["judge_model"], whole["judge_prompt_version"]) == (
        JUDGE_MODEL,
        JUDGE_PROMPT_VERSION,
    )
    assert whole["seed"] == 20260805
    disagree = {r["id"] for r in rows if r["claim"]["condition"] in ("cas 8", "cas 9")}
    assert set(found["disagreements"]) == disagree
    committed = (root / "data/judge_labels.jsonl").read_text().split("\n")
    first = json.loads(committed[0])
    assert set(first) == {"id", "claim", "labels", "verdict", "judge_prompt_version"}
    assert TEXT not in json.dumps({**first, "claim": None}, ensure_ascii=False)
    assert len([line for line in committed if line]) == 10


def test_kappa_of_one_single_class_is_null_and_the_report_says_undefined(root):
    rows, _ = sheet(root, make_run(root, ["plain"] * 4))
    label(root, rows)

    score(root, Judge(), "--live")

    (found,) = report(root)["labellers"]
    assert found["agreed"] == 4
    assert found["cohen_kappa"] is None
    assert found["supported"]["cohen_kappa"] is None
    results, block = rendered(root)
    assert results.figures["judge.kappa"].value is None
    assert "(labels by a test script): 100.0% (4/4)" in block
    assert "Cohen's kappa: undefined." in block
    assert "No sampled claim had failed in a run." in block
    assert "in these labels all 4 claims got the same one" in block
    assert "altered claims" not in block
    assert "left out" not in block


def rendered(root):
    """The report block built from the files in `root`, and the results behind it."""
    manifest = root / "data/splits/manifest.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    quotas = dict.fromkeys(
        (
            "explicit_twin",
            "implicit_date",
            "comparison",
            "refusal",
            "outside_corpus",
            "dateless",
        ),
        1,
    )
    manifest.write_text(json.dumps({"protocol_commit": "abc", "quotas": {"dev": quotas}}))
    results = build_results(root, corpus=Articles(), data_dir=root / "data/raw")
    return results, RENDERERS["judge"](results)


def test_a_new_sheet_leaves_out_the_labelled_answers(root):
    run = make_run(root, ["plain"] * 8)
    rows, _ = sheet(root, run)
    label(root, rows)
    score(root, Judge(), "--live")

    new, _ = sheet(root, run, "--exclude", "data/judge_labels.jsonl")

    assert not {row["id"] for row in rows} & {row["id"] for row in new}
    assert len(new) == 4


def test_an_unjudged_run_is_not_read_as_one_without_failures(root):
    run = make_run(root, ["plain"])
    (root / "runs" / RUN / "config.json").write_text('{"judged": false}')

    with pytest.raises(SystemExit, match="not judged"):
        sheet(root, run, size=1)


def test_claims_of_skipped_cases_are_not_drawn_and_are_published(root):
    run = make_run(root, ["plain"] * 6)

    rows, key = sheet(root, run, "--skip-cases", "dev0", "dev3")

    cases = {source["case_id"] for entry in key["items"] for source in entry["sources"]}
    assert cases == {"dev1", "dev2", "dev4", "dev5"}
    label(root, rows)
    score(root, Judge(), "--live")
    assert report(root)["skipped_cases"] == {"count": 2, "ids": ["dev0", "dev3"]}
    with pytest.raises(SystemExit, match="only 3"):
        sheet(root, run, "--skip-cases", "dev0", "dev1", "dev2")
    with pytest.raises(SystemExit, match="dev99"):
        sheet(root, run, "--skip-cases", "dev99")


def two_labellers(root, transport, first="first.jsonl", second="second.jsonl"):
    main(
        root,
        "score",
        "--labels",
        f".local/judge/{first}",
        "--labelled-by",
        "first script",
        "--labels",
        f".local/judge/{second}",
        "--labelled-by",
        "second script",
        "--live",
        transport=transport,
    )


def labels_as(root, rows, name, labels=None):
    label(root, rows, labels)
    (root / ".local/judge/labels.jsonl").rename(root / ".local/judge" / name)


def test_two_labellers_are_reported_apart_and_compared_with_each_other(root):
    rows, _ = sheet(root, make_run(root, ["plain"] * 10), size=10)
    labels_as(root, rows, "first.jsonl")
    labels_as(root, rows, "second.jsonl", {f"cas {n}": ("missing", True) for n in (0, 1)})

    two_labellers(root, Judge())

    found = report(root)
    first, second = found["labellers"]
    assert (first["labelled_by"], first["agreed"]) == ("first script", 10)
    assert (second["labelled_by"], second["agreed"]) == ("second script", 8)
    assert found["between_labellers"]["agreed"] == 8
    assert len(found["between_labellers"]["disagreements"]) == 2
    row = json.loads((root / "data/judge_labels.jsonl").read_text().split("\n")[0])
    assert [given["labelled_by"] for given in row["labels"]] == ["first script", "second script"]
    _, block = rendered(root)
    assert "(first labels, by first script)" in block
    assert "second labels, by second script:" in block
    assert "Between the first and the second labels:" in block
    assert block.count("first script") == block.count("second script") == 1
    assert "in the first labels all 10 claims got the same one" in block
    assert "in the second" not in block
    assert "human" not in block


def test_the_90_percent_rule_reads_the_first_labeller_only(root):
    rows, _ = sheet(root, make_run(root, ["plain"] * 4))
    all_missing = {f"cas {n}": ("missing", True) for n in range(4)}
    labels_as(root, rows, "first.jsonl")
    labels_as(root, rows, "second.jsonl", all_missing)

    two_labellers(root, Judge())

    with pytest.raises(SystemExit, match="change the prompt on dev"):
        two_labellers(root, Judge(), first="second.jsonl", second="first.jsonl")


def test_labels_and_labellers_come_in_pairs(root):
    rows, _ = sheet(root, make_run(root, ["plain"] * 4))
    label(root, rows)

    with pytest.raises(SystemExit, match="pairs"):
        score(root, Judge(), "--labelled-by", "someone else")


def pool(root, run, out=".local/judge/pool.jsonl"):
    main(root, "list", "--runs", run)
    return [json.loads(line) for line in (root / out).read_text().split("\n") if line]


def altered(root, run, rows, transport, *extra):
    path = root / ".local/judge/altered.jsonl"
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    main(
        root,
        "altered",
        "--claims",
        ".local/judge/altered.jsonl",
        "--runs",
        run,
        "--written-by",
        "a third script",
        *extra,
        transport=transport,
    )


def change(source, condition, changed="other case"):
    return {"source": source, "subject": "taux", "condition": condition, "changed": changed}


def test_the_pool_holds_the_candidates_left_for_altering(root):
    run = make_run(root, ["plain"] * 8)
    drawn, _ = sheet(root, run, "--skip-cases", "dev0")

    rows = pool(root, run)

    assert len(rows) == 8 - 4 - 1
    assert not {row["id"] for row in rows} & {row["id"] for row in drawn}
    assert "cas 0" not in {row["claim"]["condition"] for row in rows}
    assert set(rows[0]) == {"id", "claim", "facts", "text"}


def test_altered_claims_are_counted_as_caught_or_missed(root, capsys):
    run = make_run(root, ["plain"] * 8)
    sheet(root, run)
    first, second, third, _ = pool(root, run)
    transport = Judge({"faux 1": ("contradicts", True), "faux 2": ("consistent", False)})
    rows = [
        change(first["id"], "faux 1"),
        change(second["id"], "faux 2"),
        change(third["id"], "faux 3", "the judge lets this one through"),
    ]

    altered(root, run, rows, transport, "--dry-run")
    assert "3 new calls" in capsys.readouterr().out
    assert not transport.requests
    with pytest.raises(SystemExit, match="--live"):
        altered(root, run, rows, transport)
    altered(root, run, rows, transport, "--live")

    found = report(root)["altered"]
    assert (found["caught"], found["n"]) == (2, 3)
    assert found["missed"] == [{"id": third["id"], "changed": "the judge lets this one through"}]
    assert found["judge_prompt_version"] == JUDGE_PROMPT_VERSION
    sent = transport.requests[0]
    assert (sent.stage, sent.model) == ("judge", JUDGE_MODEL)
    assert "faux 1" in sent.prompt
    assert TEXT in sent.prompt
    capsys.readouterr()
    altered(root, run, rows, None)
    assert len(transport.requests) == 3


def test_an_unreadable_verdict_does_not_count_as_caught(root):
    run = make_run(root, ["plain"] * 5)
    sheet(root, run)
    (left,) = pool(root, run)

    altered(root, run, [change(left["id"], "faux")], Judge({"faux": ("maybe", True)}), "--live")

    found = report(root)["altered"]
    assert (found["caught"], found["n"], found["unreadable"]) == (0, 1, 1)


@pytest.mark.parametrize(
    ("row", "message"),
    [
        (lambda sheet_id, left: change(left["id"], left["claim"]["condition"]), "changes nothing"),
        (
            lambda sheet_id, left: change(left["id"], left["claim"]["condition"] + "\u00a0"),
            "changes nothing",
        ),
        (lambda sheet_id, left: change("nobody", "faux"), "unknown source"),
        (lambda sheet_id, left: change(sheet_id, "faux"), "in the sheet"),
        (lambda sheet_id, left: {**change(left["id"], "faux"), "value": "9"}, "line 1"),
    ],
)
def test_altered_rows_that_cannot_be_counted_are_refused(root, row, message):
    run = make_run(root, ["plain"] * 5)
    drawn, _ = sheet(root, run)
    (left,) = pool(root, run)
    transport = Judge()

    with pytest.raises(SystemExit, match=message):
        altered(root, run, [row(drawn[0]["id"], left)], transport, "--live")

    assert not transport.requests


@pytest.mark.parametrize("altered_first", [True, False])
def test_either_part_of_the_report_may_be_written_first(root, altered_first):
    run = make_run(root, ["plain"] * 5)
    rows, _ = sheet(root, run)
    (left,) = pool(root, run)
    label(root, rows)

    def agreement_part():
        score(root, Judge(), "--live")

    def altered_part():
        altered(
            root, run, [change(left["id"], "faux")], Judge({"faux": ("missing", True)}), "--live"
        )

    for part in (altered_part, agreement_part) if altered_first else (agreement_part, altered_part):
        part()

    found = report(root)
    assert found["altered"]["caught"] == 1
    assert found["labellers"][0]["agreed"] == 4
    _, block = rendered(root)
    assert "rewritten to be wrong, by a third script (`data/judge_altered.jsonl`)" in block
    assert "did not pass 100.0% (1/1)" in block
    assert "100.0% (4/4)" in block
    assert "that is why the altered claims are there" in block


def test_altered_claims_alone_are_reported_without_an_agreement(root):
    run = make_run(root, ["plain"] * 5)
    sheet(root, run)
    (left,) = pool(root, run)

    altered(root, run, [change(left["id"], "faux")], Judge(), "--live")

    _, block = rendered(root)
    assert "on natural claims: not run." in block
    assert "did not pass 0.0% (0/1)" in block
    path = root / "reports/judge.json"
    stale = json.loads(path.read_text())
    stale["altered"]["judge_prompt_version"] = "old"
    path.write_text(
        json.dumps({**stale, "labelled": 0, "labellers": [], "judge_prompt_version": "new"})
    )
    assert "did not pass" not in rendered(root)[1]


def test_the_report_counts_the_hard_claims_and_the_cases_left_out(root):
    run = make_run(root, ["plain"] * 4 + ["failed"] * 2)
    rows, _ = sheet(root, run, "--skip-cases", "dev0")
    label(root, rows)

    score(root, Judge(), "--live")

    found = report(root)
    assert found["hard_entries"] == 2
    assert found["labellers"][0]["largest_class"] == 4
    _, block = rendered(root)
    assert "1 dev case was left out of the draw because its verdicts had been seen." in block
    assert "2 of the 4 sampled claims were hard ones" in block


def test_the_altered_claims_are_published_and_say_who_wrote_them(root):
    run = make_run(root, ["plain"] * 5)
    sheet(root, run)
    (left,) = pool(root, run)
    rows = [change(left["id"], "faux")]

    altered(root, run, rows, Judge({"faux": ("missing", True)}), "--live")

    assert report(root)["altered"]["written_by"] == "a third script"
    published = (root / "data/judge_altered.jsonl").read_bytes()
    assert published == (root / ".local/judge/altered.jsonl").read_bytes()
    transport = Judge()
    with pytest.raises(SystemExit, match="--written-by"):
        main(
            root,
            "altered",
            "--claims",
            ".local/judge/altered.jsonl",
            "--runs",
            run,
            "--live",
            transport=transport,
        )
    assert not transport.requests


def test_the_report_says_from_how_many_cases_the_claims_come_and_how_many_are_rejected(root):
    run = make_run(root, ["plain"] * 5)
    rows, _ = sheet(root, run)
    label(root, rows, {rows[0]["claim"]["condition"]: ("missing", True)})

    with pytest.raises(SystemExit, match="below 90%"):
        score(root, Judge(), "--live")

    assert (report(root)["cases"], report(root)["rejected"]) == (4, 1)
