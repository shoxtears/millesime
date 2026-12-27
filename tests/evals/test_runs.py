import hashlib
import json
import subprocess
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from millesime.evals.runs import (
    MaskedQuestion,
    RunManifest,
    TestSetClosed,
    load_split,
    open_masked_set,
    open_test_set,
    split_path,
    write_run,
)
from millesime.schema import BenchCase, GoldQuestion

CASE = BenchCase(
    case_id="c1",
    category="refusal",
    cid=None,
    questions=(GoldQuestion(question_id="q", prompt="?", action="refuse", propositions=()),),
    notes={},
)
MASKED = MaskedQuestion(
    qid="q1",
    original_prompt="?",
    masked_prompt="?",
    stratum="never_named",
    article_cid="c",
    version_id="v",
    date=date(2001, 3, 12),
)
CANARY = json.dumps({"case_id": "_CANARY_", "canary": "do not train on this"})


def git(root: Path, *args: str) -> str:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.test"]
    command = ["git", "-C", str(root), *identity, *args]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    bench = tmp_path / "data" / "bench"
    bench.mkdir(parents=True)
    for name in ("dev", "calibration", "test", "fiscalqa_masked"):
        record = MASKED if name == "fiscalqa_masked" else CASE
        (bench / f"{name}.jsonl").write_text(f"{CANARY}\n{record.model_dump_json()}\n")
    git(tmp_path, "init", "-q")
    git(tmp_path, "commit", "-q", "--allow-empty", "-m", "start")
    return tmp_path


@pytest.mark.parametrize("name", ["dev", "calibration"])
def test_open_splits_load(repo: Path, name: str) -> None:
    assert load_split(name, root=repo) == [CASE]


@pytest.mark.parametrize(("name", "file"), [("challenge_dev", "dev"), ("challenge_eval", "eval")])
def test_challenge_splits_are_open_and_read_from_their_own_folder(
    repo: Path, name: str, file: str
) -> None:
    challenge = repo / "data" / "challenge"
    challenge.mkdir(parents=True)
    own = CASE.model_copy(update={"case_id": name})
    (challenge / f"{file}.jsonl").write_text(f"{CANARY}\n{own.model_dump_json()}\n")

    assert load_split(name, root=repo) == [own]
    assert split_path(repo, name) == challenge / f"{file}.jsonl"


@pytest.mark.parametrize("name", ["test", "fiscalqa_masked"])
def test_closed_splits_do_not_load(repo: Path, name: str) -> None:
    with pytest.raises(TestSetClosed):
        load_split(name, root=repo)


def test_unknown_split_is_rejected(repo: Path) -> None:
    with pytest.raises(ValueError, match="unknown"):
        load_split("../bench/test", root=repo)


def test_open_test_set_is_logged(repo: Path) -> None:
    assert open_test_set("confirmatory run", root=repo) == [CASE]
    assert open_masked_set("masked run", root=repo) == [MASKED]

    log = (repo / "runs" / "test_access.log").read_text().splitlines()
    first, second = (json.loads(line) for line in log)
    file = repo / "data" / "bench" / "test.jsonl"
    assert first["reason"] == "confirmatory run"
    assert first["name"] == "test"
    assert first["sha256"] == hashlib.sha256(file.read_bytes()).hexdigest()
    assert first["commit"] == git(repo, "rev-parse", "HEAD")
    assert datetime.fromisoformat(first["time"]).tzinfo is not None
    assert second["name"] == "fiscalqa_masked"


@pytest.mark.parametrize("opener", [open_test_set, open_masked_set])
def test_opening_without_a_reason_is_rejected_and_not_logged(repo: Path, opener) -> None:
    with pytest.raises(ValueError, match="reason"):
        opener("  ", root=repo)
    assert not (repo / "runs").exists()


def test_write_run(tmp_path: Path) -> None:
    manifest = RunManifest(
        run_id="r1",
        created_at=datetime(2026, 1, 2, tzinfo=UTC),
        git_commit="abc",
        git_dirty=False,
        dataset_sha256={"dev.jsonl": "0" * 64},
        arm="single-pass",
        model_ids=("claude-haiku-5-5",),
        prompts_hash="p",
        seed=1,
        split="dev",
        cost_nano_usd=12,
        latency_p50_s=1.0,
        latency_p95_s=2.0,
    )
    directory = write_run(manifest, [{"case_id": "c1", "grounded": True}], root=tmp_path)

    assert directory == tmp_path / "runs" / "r1"
    assert RunManifest.model_validate_json((directory / "manifest.json").read_text()) == manifest
    items = (directory / manifest.results_path).read_text().splitlines()
    assert [json.loads(line) for line in items] == [{"case_id": "c1", "grounded": True}]
    with pytest.raises(FileExistsError):
        write_run(manifest, [], root=tmp_path)
