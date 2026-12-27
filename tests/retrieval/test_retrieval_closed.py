import hashlib
import json
import subprocess
from datetime import date
from pathlib import Path
from typing import cast

import pytest

from millesime.evals.confirmatory import (
    Refused,
    RetrievalConfiguration,
    add_listed,
    listed,
)
from millesime.evals.runs import MaskedQuestion, RunManifest
from millesime.quantities import Unit
from millesime.retrieval.candidates import Connection
from millesime.retrieval.evaluate import (
    _record,
    closed_queries,
    closed_run_id,
    open_datasets,
    repository_state,
)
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


@pytest.mark.parametrize("split", ["test", "fiscalqa_masked"])
def test_a_record_names_the_committed_state_and_the_file_it_read(repo, split):
    add_listed("retrieval", BM25, root=repo)
    commit(repo)
    state = repository_state(repo)
    read = (repo / "data" / "bench" / f"{split}.jsonl").read_bytes()
    # A lexical arm needs no vectors, hence no database here.
    (dataset,) = open_datasets(
        cast("Connection", None), split, [(BM25, None)], "final", repo, root=repo
    )
    # What the run itself writes does not count against the tree.
    (repo / "reports").mkdir()
    (repo / "reports" / "retrieval_dev.json").write_text("{}")
    rankings = {(q.question_id, q.on): [] for q in dataset.queries}

    run_id = _record(
        dataset,
        "bm25",
        (),
        "",
        rankings,
        {"p50": 0.1, "p95": 0.2},
        configuration=BM25,
        state=state,
        root=repo,
    )

    content = (repo / "runs" / run_id / "manifest.json").read_text()
    manifest = RunManifest.model_validate_json(content)
    assert manifest.dataset_sha256 == {f"{split}.jsonl": hashlib.sha256(read).hexdigest()}
    assert (manifest.git_commit, manifest.git_dirty) == (state.commit, False)


@pytest.mark.parametrize(
    "path", ["pyproject.toml", "data/bench/dev.jsonl", "src/module.py", "data/confirmatory.json"]
)
def test_an_uncommitted_file_makes_the_tree_dirty(repo, path):
    (repo / path).parent.mkdir(parents=True, exist_ok=True)
    (repo / path).write_text("x")

    assert repository_state(repo).dirty
