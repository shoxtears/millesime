import argparse
import hashlib
import json
import subprocess
import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import psycopg
import pytest
from agent_fakes import Articles, FakeRetriever, Scripted, answer, scripted_llm
from pydantic import BaseModel

from millesime.agent import Outcome, evaluate, single_pass
from millesime.agent.common import DEPTH
from millesime.agent.confirmatory import Refused, run_id, write_confirmatory
from millesime.agent.evaluate import (
    configuration,
    load_cases,
    outcome_lines,
    parse_arguments,
    projection,
    score_bench,
    score_questions,
)
from millesime.agent.graph import MAX_CALLS
from millesime.data.corpus import FiscalQuestion
from millesime.dates.model import DATE_PROMPT_VERSION
from millesime.evals.confirmatory import add_listed
from millesime.evals.fiscalqa import Nugget
from millesime.index.spec import SPECS
from millesime.quantities import Unit
from millesime.schema import BenchCase, GoldProposition, GoldQuestion

PROMPT = "Quel était le taux de la taxe sur les jardins au 1er mars 2012 ?"


class Gate(BaseModel):
    system: str
    version: str


def case(case_id: str = "c1") -> BenchCase:
    text = Articles().version("OLD900")
    assert text is not None
    proposition = GoldProposition(
        on=date(2012, 3, 1),
        cid="CID-900",
        version_id="OLD900",
        subject="taux de la taxe sur les jardins",
        condition="",
        value="12",
        unit=Unit.PERCENT,
        span=text.text,
        span_start=0,
        span_end=len(text.text),
    )
    question = GoldQuestion(
        question_id=f"{case_id}-q", prompt=PROMPT, action="answer", propositions=(proposition,)
    )
    return BenchCase(
        case_id=case_id, category="implicit_date", cid="CID-900", questions=(question,), notes={}
    )


def run(tmp_path, replies):
    articles = Articles()
    transport = Scripted(replies)
    llm = scripted_llm(transport, tmp_path)
    return articles, llm, transport, single_pass(FakeRetriever(articles), articles, llm)


def test_scores_a_split_and_judges_only_what_the_program_cannot_settle(tmp_path):
    right = answer(("P1", "2012-03-01", "OLD900"))
    verdict = {"condition": "consistent", "supported": True, "reason": "ok"}
    articles, llm, transport, system = run(tmp_path, {"answer": [right], "judge": [verdict]})

    result = score_bench(system, [case()], articles, llm, workers=2)

    assert result.metrics is not None
    assert result.metrics.overall.grounded_accuracy.value == 1.0
    assert result.metrics.overall.coverage.value == 1.0
    assert transport.stages() == ["answer", "judge"]
    (item,) = result.items
    assert item["case_id"] == "c1"
    outcomes = item["outcomes"]
    assert isinstance(outcomes, dict)
    assert Outcome.model_validate(outcomes["c1-q"]).steps[-1].node == "answer"
    assert result.costs == [item["cost_nanousd"]]
    assert result.judge_cost_nanousd > 0


def test_a_wrong_version_is_an_error_without_a_judge_call(tmp_path):
    wrong = answer(("P2", "2012-03-01", "OTHER"))
    claims = cast("list[dict[str, str]]", wrong["claims"])
    claims[0].update(value="40", unit="€")
    articles, llm, transport, system = run(tmp_path, {"answer": [wrong]})

    result = score_bench(system, [case()], articles, llm, workers=1)

    assert result.metrics is not None
    assert result.metrics.overall.error_share.value == 1.0
    assert transport.stages() == ["answer"]


def test_scores_fiscalqa_with_its_own_rubric(tmp_path):
    right = answer(("P1", "2012-03-01", "OLD900"))
    articles, _, _, system = run(tmp_path, {"answer": [right]})
    question = FiscalQuestion(
        qid="q1",
        prompt=PROMPT,
        date_anchor=date(2012, 3, 1),
        code="CGI",
        article_cid="CID-900",
        version_id="OLD900",
        canonical_answer="12 %",
    )
    nuggets = {"q1": (Nugget(nugget_id="n", kind="numeric_tol", target=12),)}

    result = score_questions(system, [question], articles, nuggets, workers=1)

    assert result.score.pooled("single_pass").strict == 1.0
    assert result.recall.hits == 1
    outcome = Outcome.model_validate(result.items[0]["outcome"])
    assert outcome.answer is not None
    assert outcome.answer.action == "answer"


def test_projects_the_cost_without_any_call(tmp_path):
    articles = Articles()

    projected = projection(
        "agent", [case(str(i)) for i in range(7)], FakeRetriever(articles), articles
    )

    assert 0 < projected.expected_nanousd < projected.bound_nanousd
    assert projected.cases == 7


def test_a_closed_split_stores_scores_and_answers_but_no_question(tmp_path):
    right = answer(("P1", "2012-03-01", "OLD900"))
    verdict = {"condition": "consistent", "supported": True, "reason": "ok"}
    articles, llm, _, system = run(tmp_path, {"answer": [right], "judge": [verdict]})

    result = score_bench(system, [case()], articles, llm, workers=1, closed=True)

    (item,) = result.items
    assert PROMPT not in json.dumps(item, ensure_ascii=False)
    assert result.metrics is not None
    assert result.metrics.overall.grounded_accuracy.value == 1.0
    outcomes = item["outcomes"]
    assert isinstance(outcomes, dict)
    stored = Outcome.model_validate(outcomes["c1-q"])
    # Checked while the question was at hand: the abstention gate needs it.
    assert stored.steps[-1].node == "verify"
    assert stored.violations == ()


@pytest.mark.parametrize("extra", [["--limit", "1"], ["--dry-run"]])
def test_the_test_split_is_not_run_in_part(tmp_path, extra):
    arguments = parse_arguments(["--system", "agent", "--split", "test", "--reason", "r", *extra])

    with pytest.raises(Refused, match="whole"):
        load_cases(arguments, root=tmp_path)


def config(tmp_path, *arguments: str):
    return configuration(parse_arguments(["--split", "test", *arguments]), root=tmp_path)


def test_a_configuration_names_everything_that_changes_an_answer(tmp_path):
    add_listed("gates", Gate(system="agent", version="abc123"), root=tmp_path)

    searched = config(tmp_path, "--system", "agent")
    closed = config(tmp_path, "--system", "closed_book")

    assert searched.embedder == SPECS["BAAI/bge-m3"].key
    assert (searched.depth, searched.max_calls, searched.gate) == (DEPTH, MAX_CALLS, "abc123")
    assert searched.date_prompt_hash == closed.date_prompt_hash == DATE_PROMPT_VERSION
    assert (closed.depth, closed.max_calls, closed.gate, closed.embedder) == (None,) * 4


def test_other_weights_in_the_same_folder_are_another_configuration(tmp_path):
    model = tmp_path / "tuned"
    model.mkdir()
    digests = []
    for weights in ("one", "two"):
        (model / "model.safetensors").write_text(weights)
        digests.append(config(tmp_path, "--system", "single_pass", "--embedder", str(model)).digest)

    assert digests[0] != digests[1]


def test_the_larger_model_takes_a_named_share_of_the_first_cases(tmp_path):
    bench = tmp_path / "data" / "bench"
    bench.mkdir(parents=True)
    cases = [case(f"dev-implicit_date-{rank:04}") for rank in (3, 1, 2, 4)]
    (bench / "dev.jsonl").write_text("".join(f"{c.model_dump_json()}\n" for c in cases))
    arguments = parse_arguments(["--system", "agent", "--first-cases", "2"])

    chosen = load_cases(arguments, root=tmp_path)

    assert [c.case_id[-1] for c in chosen] == ["1", "2"]
    assert configuration(arguments, root=tmp_path).first_cases == 2


def test_a_run_record_holds_its_whole_configuration(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(evaluate, "_git", lambda *arguments: "c")
    source = tmp_path / "dev.jsonl"
    source.write_text("")
    arguments = parse_arguments(["--system", "single_pass"])

    directory = evaluate._write(arguments, source, [], [1], [1], 0, ("m",))

    recorded = json.loads((directory / "config.json").read_text())["configuration"]
    assert recorded == configuration(arguments).model_dump(mode="json")


def test_a_second_sample_is_not_judged_and_holds_no_score(tmp_path, monkeypatch):
    right = answer(("P1", "2012-03-01", "OLD900"))
    articles, llm, transport, system = run(tmp_path, {"answer": [right]})

    result = score_bench(system, [case()], articles, llm, sample=1, workers=1)

    assert transport.stages() == ["answer"]
    assert result.metrics is None
    assert (result.judge_cost_nanousd, result.unreadable_verdicts) == (0, 0)
    (item,) = result.items
    assert not {"score", "verdicts"} & set(item)
    lines = outcome_lines(result, sample=1, closed=False)
    assert "not judged" in lines
    assert "grounded" not in lines

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(evaluate, "_git", lambda *arguments: "c")
    source = tmp_path / "dev.jsonl"
    source.write_text("")
    for sample in (0, 1):
        # Ids carry the second only, so each sample gets a directory of its own.
        (tmp_path / str(sample)).mkdir()
        monkeypatch.chdir(tmp_path / str(sample))
        arguments = parse_arguments(["--system", "single_pass", "--sample", str(sample)])
        directory = evaluate._write(arguments, source, [], [1], [1], 0, ("m",))
        recorded = json.loads((directory / "config.json").read_text())
        assert recorded["judged"] is (sample == 0)


def test_the_projection_of_a_second_sample_leaves_the_judge_out():
    articles = Articles()

    first, second = (
        projection("single_pass", [case()], FakeRetriever(articles), articles, sample=sample)
        for sample in (0, 1)
    )

    assert second.expected_nanousd < first.expected_nanousd
    assert second.bound_nanousd < first.bound_nanousd


class Chunks:
    """A database that holds ten chunks, `embedded` of them with a vector."""

    def __init__(self, embedded: int) -> None:
        self.embedded = embedded

    def execute(self, query, parameters=None):
        return self

    def fetchone(self):
        return (10, self.embedded)


def git(root, *arguments: str) -> None:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.test"]
    command = ["git", "-C", str(root), *identity, *arguments]
    subprocess.run(command, check=True, capture_output=True)


def listed_test_run(root, monkeypatch, *, embedded: int) -> list[str]:
    """A repository in which one test run is allowed; the returned list notes model loads."""
    bench = root / "data" / "bench"
    bench.mkdir(parents=True)
    (bench / "test.jsonl").write_text(f"{case().model_dump_json()}\n")
    git(root, "init", "-q")
    argv = ["--system", "single_pass", "--split", "test", "--reason", "final run"]
    for system in ("agent", "single_pass"):
        add_listed("gates", Gate(system=system, version=f"g-{system}"), root=root)
    write_confirmatory(configuration(parse_arguments(argv), root=root), root=root)
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "listed")

    loads: list[str] = []

    def load_embedder(name: str):
        loads.append(name)
        raise MemoryError("no room for the model")

    monkeypatch.setitem(
        sys.modules, "millesime.index.embed", SimpleNamespace(load_embedder=load_embedder)
    )
    monkeypatch.setattr(psycopg, "connect", lambda *a, **k: Chunks(embedded))
    monkeypatch.setattr(sys, "argv", ["evaluate", *argv])
    monkeypatch.chdir(root)
    return loads


def test_a_test_run_without_its_vectors_leaves_no_trace(tmp_path, monkeypatch):
    loads = listed_test_run(tmp_path, monkeypatch, embedded=4)

    with pytest.raises(SystemExit, match="refused: vectors of") as ended:
        evaluate.main()

    assert ended.value.code != 0
    assert not loads
    assert not (tmp_path / "runs").exists()


def test_a_test_run_whose_model_does_not_load_leaves_no_trace(tmp_path, monkeypatch):
    loads = listed_test_run(tmp_path, monkeypatch, embedded=10)

    with pytest.raises(MemoryError):
        evaluate.main()

    assert loads
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize("extra", [["--limit", "1"], ["--dry-run"]])
def test_a_partial_test_run_is_refused_before_anything_is_loaded(tmp_path, monkeypatch, extra):
    loads = listed_test_run(tmp_path, monkeypatch, embedded=10)
    monkeypatch.setattr(sys, "argv", [*sys.argv, *extra])

    with pytest.raises(SystemExit, match="whole"):
        evaluate.main()

    assert not loads


def test_a_challenge_run_records_the_digest_of_its_own_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(evaluate, "_git", lambda *arguments: "c")
    source = tmp_path / "data" / "challenge" / "dev.jsonl"
    source.parent.mkdir(parents=True)
    source.write_text(f"{case().model_dump_json()}\n")
    arguments = parse_arguments(["--system", "single_pass", "--split", "challenge_dev"])

    assert load_cases(arguments, root=tmp_path) == [case()]
    assert evaluate.source_of(arguments.split) == Path("data/challenge/dev.jsonl")
    directory = evaluate._write(arguments, source, [], [1], [1], 0, ("m",))

    manifest = json.loads((directory / "manifest.json").read_text())
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    assert manifest["dataset_sha256"] == {"challenge_dev.jsonl": digest}


def challenge(root: Path, system: str = "single_pass", *more: str) -> argparse.Namespace:
    argv = ["--system", system, "--split", "challenge_eval", "--reason", "item 14", *more]
    return parse_arguments(argv)


def commit_all(root: Path) -> None:
    git(root, "add", "-A", "--", ".", ":(exclude)runs")
    git(root, "commit", "-q", "--allow-empty", "-m", "state")


@pytest.fixture
def challenge_repo(tmp_path: Path) -> Path:
    """A repository with one challenge case and the default single pass listed."""
    (tmp_path / "data" / "challenge").mkdir(parents=True)
    (tmp_path / "data" / "challenge" / "eval.jsonl").write_text(f"{case().model_dump_json()}\n")
    git(tmp_path, "init", "-q")
    write_confirmatory(configuration(challenge(tmp_path), root=tmp_path), root=tmp_path)
    commit_all(tmp_path)
    return tmp_path


def finished(root: Path, name: str) -> None:
    (root / "runs" / name).mkdir(parents=True)
    (root / "runs" / name / "manifest.json").write_text("{}")


def test_a_listed_arm_runs_on_the_challenge_cases_and_its_start_is_noted(challenge_repo):
    assert load_cases(challenge(challenge_repo), root=challenge_repo) == [case()]

    [start] = (challenge_repo / "runs" / "test_starts.log").read_text().splitlines()
    assert json.loads(start)["run"] == "*-challenge_eval-single_pass-s0"


def test_the_challenge_cases_refuse_an_unlisted_configuration(challenge_repo):
    arguments = challenge(challenge_repo, "single_pass", "--passages", "3")

    with pytest.raises(Refused, match="not listed"):
        load_cases(arguments, root=challenge_repo)
    assert not (challenge_repo / "runs").exists()


def test_the_challenge_cases_refuse_a_changed_tree(challenge_repo):
    (challenge_repo / "scratch.txt").write_text("x")

    with pytest.raises(Refused, match="uncommitted"):
        load_cases(challenge(challenge_repo), root=challenge_repo)


@pytest.mark.parametrize("cut", [["--limit", "1"], ["--first-cases", "1"], ["--dry-run"]])
def test_the_challenge_cases_run_whole(challenge_repo, cut):
    arguments = challenge(challenge_repo, "single_pass", *cut)

    with pytest.raises(Refused, match="whole"):
        load_cases(arguments, root=challenge_repo)
    assert not (challenge_repo / "runs").exists()


def test_the_challenge_cases_run_once_for_a_system_and_sample(challenge_repo):
    arguments = challenge(challenge_repo)
    listed = configuration(arguments, root=challenge_repo)
    finished(challenge_repo, run_id(listed, "challenge_eval", "20260101T000000"))

    with pytest.raises(Refused, match="already run"):
        load_cases(arguments, root=challenge_repo)


@pytest.mark.parametrize("other", [("single_pass", 1), ("current_text", 0), ("agent", 0)])
def test_the_run_of_another_arm_or_sample_does_not_count(challenge_repo, other):
    system, sample = other
    ran = configuration(
        challenge(challenge_repo, system, "--sample", str(sample)), root=challenge_repo
    )
    finished(challenge_repo, run_id(ran, "challenge_eval", "20260101T000000"))

    assert load_cases(challenge(challenge_repo), root=challenge_repo) == [case()]


def test_a_broken_challenge_run_starts_again_at_its_commit_only(challenge_repo):
    arguments = challenge(challenge_repo)
    load_cases(arguments, root=challenge_repo)

    assert load_cases(arguments, root=challenge_repo) == [case()]

    (challenge_repo / "change.txt").write_text("x")
    commit_all(challenge_repo)
    with pytest.raises(Refused, match="may be resumed there only"):
        load_cases(arguments, root=challenge_repo)


def test_the_challenge_development_cases_stay_open(tmp_path):
    (tmp_path / "data" / "challenge").mkdir(parents=True)
    (tmp_path / "data" / "challenge" / "dev.jsonl").write_text(f"{case().model_dump_json()}\n")
    arguments = parse_arguments(
        ["--system", "single_pass", "--split", "challenge_dev", "--limit", "1"]
    )

    assert load_cases(arguments, root=tmp_path) == [case()]
    assert not (tmp_path / "runs").exists()
