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

    found = report(root)
    assert (found["labelled"], found["agreed"]) == (10, 8)
    # Both sides: 7 pass, 2 reject, 1 missing. Chance 0.54, so (0.8 - 0.54) / 0.46.
    assert found["cohen_kappa"] == pytest.approx(13 / 23)
    assert found["condition"] == {"agreed": 8, "cohen_kappa": pytest.approx(13 / 23)}
    assert found["supported"] == {"agreed": 10, "cohen_kappa": 1.0}
    # Passes: 7 of 10 on each side. Chance 0.58.
    assert found["passes"] == {"agreed": 8, "cohen_kappa": pytest.approx(11 / 21)}
    assert found["labelled_by"] == "a test script"
    assert (found["judge_model"], found["judge_prompt_version"]) == (
        JUDGE_MODEL,
        JUDGE_PROMPT_VERSION,
    )
    assert found["seed"] == 20260805
    disagree = {r["id"] for r in rows if r["claim"]["condition"] in ("cas 8", "cas 9")}
    assert set(found["disagreements"]) == disagree
    committed = (root / "data/judge_labels.jsonl").read_text().split("\n")
    first = json.loads(committed[0])
    assert set(first) == {"id", "claim", "label", "verdict", "judge_prompt_version"}
    assert TEXT not in json.dumps({**first, "claim": None}, ensure_ascii=False)
    assert len([line for line in committed if line]) == 10


def test_kappa_of_one_single_class_is_null_and_the_report_says_undefined(root):
    rows, _ = sheet(root, make_run(root, ["plain"] * 4))
    label(root, rows)

    score(root, Judge(), "--live")

    found = report(root)
    assert found["agreed"] == 4
    assert found["cohen_kappa"] is None
    assert found["supported"]["cohen_kappa"] is None
    manifest = root / "data/splits/manifest.json"
    manifest.parent.mkdir(parents=True)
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
    assert results.figures["judge.kappa"].value is None
    block = RENDERERS["judge"](results)
    assert "a test script: undefined." in block
    assert "100.0% (4/4)" in block
    assert "agreement describes this sample" in block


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
