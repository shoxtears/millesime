import json
import subprocess
from datetime import date
from pathlib import Path

import pytest

from millesime.evals.confirmatory import (
    Refused,
    RetrievalConfiguration,
    add_listed,
    listed,
)
from millesime.evals.runs import MaskedQuestion
from millesime.quantities import Unit
from millesime.retrieval.evaluate import closed_queries, closed_run_id
from millesime.schema import BenchCase, GoldProposition, GoldQuestion

BM25 = RetrievalConfiguration(arm="bm25", embedder=None, reranker=None)
DENSE = RetrievalConfiguration(arm="dense", embedder="model@abc", reranker=None)


def proposition() -> GoldProposition:
    return GoldProposition(
        on=date(2012, 3, 1),
        cid="A",
        version_id="A2",
        subject="",
        condition="",
        value="12",
        unit=Unit.PERCENT,
        span="12",
        span_start=0,
        span_end=2,
    )


CASE = BenchCase(
    case_id="c1",
    category="implicit_date",
    cid="A",
    questions=(
        GoldQuestion(question_id="q1", prompt="?", action="answer", propositions=(proposition(),)),
    ),
    notes={},
)
MASKED = MaskedQuestion(
    qid="m1",
    original_prompt="Que dit l'article 39 ?",
    masked_prompt="Que dit le texte ?",
    stratum="named",
    article_cid="A",
    version_id="A2",
    date=date(2012, 3, 1),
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
    (bench / "fiscalqa_masked.jsonl").write_text(f"{MASKED.model_dump_json()}\n")
    git(tmp_path, "init", "-q")
    commit(tmp_path)
    return tmp_path


def log(repo: Path) -> Path:
    return repo / "runs" / "test_access.log"


def test_reads_a_closed_set_for_listed_arms_and_logs_it(repo):
    for configuration in (BM25, DENSE):
        add_listed("retrieval", configuration, root=repo)
    commit(repo)

    (test,) = closed_queries("test", [BM25, DENSE], "final run", root=repo)
    (masked,) = closed_queries("fiscalqa_masked", [BM25], "final run", root=repo)

    assert (test.question_id, test.stratum, test.cid) == ("q1", "implicit_date", "A")
    assert (masked.question_id, masked.stratum) == ("m1", "names the article")
    assert masked.prompt == "Que dit le texte ?"
    assert len(log(repo).read_text().splitlines()) == 2


@pytest.mark.parametrize(
    ("configurations", "reason", "match"),
    [
        ([BM25], None, "--reason"),
        ([BM25, DENSE], "final run", "not listed"),
        ([BM25.model_copy(update={"reranker": "other"})], "final run", "not listed"),
    ],
)
def test_refuses_without_reading(repo, configurations, reason, match):
    add_listed("retrieval", BM25, root=repo)
    commit(repo)

    with pytest.raises(Refused, match=match):
        closed_queries("test", configurations, reason, root=repo)

    assert not log(repo).exists()


def test_refuses_an_uncommitted_list(repo):
    add_listed("retrieval", BM25, root=repo)

    with pytest.raises(Refused, match="uncommitted"):
        closed_queries("test", [BM25], "final run", root=repo)


def test_an_arm_runs_once_on_each_closed_set(repo):
    add_listed("retrieval", BM25, root=repo)
    commit(repo)
    directory = repo / "runs" / closed_run_id(BM25, "test", "20260101T000000")
    directory.mkdir(parents=True)
    (directory / "manifest.json").write_text("{}")

    with pytest.raises(Refused, match="already"):
        closed_queries("test", [BM25], "again", root=repo)

    assert closed_queries("fiscalqa_masked", [BM25], "first time there", root=repo)


def test_the_list_keeps_the_entries_of_both_programs(repo):
    path = repo / "data" / "confirmatory.json"
    path.write_text(json.dumps({"configurations": [{"system": "agent"}]}))

    assert add_listed("retrieval", BM25, root=repo)
    assert not add_listed("retrieval", BM25, root=repo)
    assert add_listed("configurations", DENSE, root=repo)

    assert listed("retrieval", root=repo) == [BM25.model_dump(mode="json")]
    assert listed("configurations", root=repo)[0] == {"system": "agent"}
    assert len(listed("configurations", root=repo)) == 2
