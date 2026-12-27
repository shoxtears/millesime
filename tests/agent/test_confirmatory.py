import subprocess
from pathlib import Path

import pytest
from agent_fakes import Articles, FakeRetriever, Scripted, answer, evidence, plan, scripted_llm

from millesime.agent import agent
from millesime.agent.confirmatory import (
    Configuration,
    Refused,
    open_confirmatory,
    redact,
    run_id,
    write_confirmatory,
)
from millesime.schema import BenchCase, GoldQuestion

CASE = BenchCase(
    case_id="c1",
    category="refusal",
    cid=None,
    questions=(GoldQuestion(question_id="q", prompt="?", action="refuse", propositions=()),),
    notes={},
)
CONFIGURATION = Configuration(
    system="agent",
    model="claude-haiku-5-5",
    retriever="hybrid",
    embedder="BAAI/bge-m3",
    passages=8,
    cost_limit_usd=0.02,
    sample=0,
    prompts_hash="abc",
)


def git(root: Path, *args: str) -> None:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.test"]
    subprocess.run(["git", "-C", str(root), *identity, *args], check=True, capture_output=True)


def commit(root: Path) -> None:
    git(root, "add", "-A", "--", ".", ":(exclude)runs")
    git(root, "commit", "-q", "--allow-empty", "-m", "state")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    bench = tmp_path / "data" / "bench"
    bench.mkdir(parents=True)
    (bench / "test.jsonl").write_text(f"{CASE.model_dump_json()}\n")
    git(tmp_path, "init", "-q")
    commit(tmp_path)
    return tmp_path


def listed(repo: Path) -> None:
    write_confirmatory(CONFIGURATION, root=repo)
    commit(repo)


def refused(repo: Path, match: str, configuration=CONFIGURATION, reason="final run") -> None:
    with pytest.raises(Refused, match=match):
        open_confirmatory(configuration, reason, root=repo)
    # Nothing was read, so nothing was logged.
    assert not (repo / "runs" / "test_access.log").exists()


def test_opens_a_listed_configuration_and_logs_it(repo):
    listed(repo)

    assert open_confirmatory(CONFIGURATION, "final run", root=repo) == [CASE]
    assert "final run" in (repo / "runs" / "test_access.log").read_text()


def test_refuses_without_a_reason(repo):
    listed(repo)
    refused(repo, "--reason", reason=" ")


def test_refuses_a_dirty_tree(repo):
    listed(repo)
    (repo / "new.py").write_text("x = 1\n")
    refused(repo, "uncommitted")


def test_refuses_without_the_confirmatory_file(repo):
    refused(repo, "confirmatory.json is missing")


@pytest.mark.parametrize(
    "change", [{"passages": 9}, {"sample": 1}, {"prompts_hash": "other"}, {"model": "m"}]
)
def test_refuses_a_configuration_that_is_not_listed(repo, change):
    listed(repo)
    refused(repo, "not listed", CONFIGURATION.model_copy(update=change))


def test_refuses_a_second_finished_run_but_replays_an_interrupted_one(repo):
    listed(repo)
    directory = repo / "runs" / run_id(CONFIGURATION, "test", "20260101T000000")
    directory.mkdir(parents=True)

    assert open_confirmatory(CONFIGURATION, "replay", root=repo) == [CASE]

    (directory / "manifest.json").write_text("{}")
    (repo / "runs" / "test_access.log").unlink()
    refused(repo, "already")


def test_a_stored_outcome_of_a_closed_split_holds_no_question_text(tmp_path):
    question = "Quel était le taux de la taxe sur les jardins au 1er mars 2012 ?"
    articles = Articles()
    transport = Scripted(
        {
            "plan": [plan("taxe jardins paraphrase")],
            "evidence": [evidence(False, query="seconde paraphrase"), evidence(True, "P1")],
            "answer": [answer(("P1", "2012-03-01", "OLD900"))],
        }
    )
    outcome = agent(FakeRetriever(articles), articles, scripted_llm(transport, tmp_path)).run(
        question
    )

    stored = redact(outcome)

    text = stored.model_dump_json()
    for leaked in (question, "1er mars", "paraphrase"):
        assert leaked not in text
    assert stored.answer == outcome.answer
    assert [step.node for step in stored.steps] == [step.node for step in outcome.steps]
