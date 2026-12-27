import json
from collections.abc import Sequence
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from millesime.evals.confirmatory import Refused
from millesime.evals.runs import RunManifest, write_run
from millesime.index.spec import BGE_M3, EmbedderSpec
from training import compare

_RERANKER = "example/reranker@1"
_DAY = date(2024, 1, 1)
_QUESTIONS = {"q1": "A", "q2": "B", "q3": "C"}


def _tuned_directory(root: Path) -> Path:
    directory = root / "models" / "tiny-tuned"
    directory.mkdir(parents=True)
    (directory / "model.safetensors").write_bytes(b"made-up weights")
    state = {
        "history": [
            {"epoch": 0, "step": 0, "recall": 0.89, "swap_gb": 1.0},
            {"epoch": 1, "step": 4, "recall": 0.95, "swap_gb": 1.0},
            {"epoch": 2, "step": 8, "recall": 0.95, "swap_gb": 1.0},
        ],
        "step": 8,
        "seconds": 12.5,
        "finished": True,
        "stopped_because": "",
    }
    (directory / "training_state.json").write_text(json.dumps(state))
    return directory


def _write(
    root: Path,
    split: str,
    arm: str,
    embedder: str,
    missed: Sequence[str] = (),
    *,
    questions: dict[str, str] = _QUESTIONS,
    day: int = 1,
    seed: int = 0,
    dirty: bool = False,
) -> str:
    models = (embedder, _RERANKER) if "rerank" in arm else (embedder,)
    run_id = f"retrieval-202601{day:02}T000000-{split}-{arm}-{embedder.split('/')[-1][:8]}"
    manifest = RunManifest(
        run_id=run_id,
        created_at=datetime(2026, 1, day, tzinfo=UTC),
        git_commit="c" * 40,
        git_dirty=dirty,
        dataset_sha256={f"{split}.jsonl": "d"},
        arm=arm,
        model_ids=models,
        prompts_hash=embedder,
        seed=seed,
        split=split,
        cost_nano_usd=0,
        latency_p50_s=0.1,
        latency_p95_s=0.2,
    )
    write_run(
        manifest,
        [
            {
                "question_id": question,
                "stratum": "implicit_date",
                "on": _DAY.isoformat(),
                "gold": [cid, "v"],
                "ranked": [["Z", "v"]] if question in missed else [[cid, "v"]],
            }
            for question, cid in questions.items()
        ],
        root=root,
    )
    return run_id


def _project(root: Path) -> Path:
    for path, content in (
        ("data/splits/manifest.json", {"protocol_commit": "a" * 40}),
        ("training/manifest.json", {"pairs": {"training": 10, "held_out": 2}}),
    ):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(json.dumps(content))
    return _tuned_directory(root)


def _runs(root: Path, tuned: Path, skip: tuple[str, str] | None = None) -> None:
    """The base misses q1 and the tuned model misses q2: one gained and one lost."""
    key = EmbedderSpec(name=str(tuned), revision=None).key
    for split in compare.SPLITS:
        for base_arm, tuned_arm in compare.PAIRS.values():
            _write(root, split, base_arm, BGE_M3.key, missed=("q1", "q3"))
            if (split, tuned_arm) != skip:
                _write(root, split, tuned_arm, key, missed=("q2",))


def test_gain_and_loss_over_articles(tmp_path: Path) -> None:
    tuned = _project(tmp_path)
    _runs(tmp_path, tuned)
    report = compare.build(tmp_path, BGE_M3.name, tuned)
    at = report.comparisons["dev"]["dense"].at["5"]
    assert (at.base_recall, at.tuned_recall) == (round(1 / 3, 6), round(2 / 3, 6))
    assert at.difference == round(1 / 3, 6)
    assert at.lower <= at.difference <= at.upper
    assert (at.gained, at.lost, at.lost_ids) == (2, 1, ("q2",))
    assert report.comparisons["dev"]["dense"].at["10"].lost_ids is None
    assert report.comparisons["fiscalqa_original"]["hybrid"].at["1"].lost_ids is None
    assert report.training.kept_epoch == 1
    assert report.training.recall_by_epoch == {0: 0.89, 1: 0.95, 2: 0.95}
    assert (report.training.steps, report.training.seconds) == (8, 12.5)
    assert report.training.pairs == {"training": 10, "held_out": 2}


def test_newest_clean_run_counts(tmp_path: Path) -> None:
    tuned = _project(tmp_path)
    _runs(tmp_path, tuned)
    key = EmbedderSpec(name=str(tuned), revision=None).key
    newer = _write(tmp_path, "dev", "dense", key, missed=("q1", "q2", "q3"), day=2)
    _write(tmp_path, "dev", "dense", key, day=3, dirty=True)
    found = compare.build(tmp_path, BGE_M3.name, tuned).comparisons["dev"]["dense"]
    assert found.runs["tuned"] == newer
    assert (found.at["5"].gained, found.at["5"].lost) == (0, 1)


def test_closed_runs_are_never_opened(tmp_path: Path) -> None:
    tuned = _project(tmp_path)
    _runs(tmp_path, tuned)
    for split in ("test", "fiscalqa_masked"):
        directory = tmp_path / "runs" / f"retrieval-20260101T000000-{split}-dense-x"
        directory.mkdir()
        (directory / "manifest.json").write_text("not to be read")
    report = compare.build(tmp_path, BGE_M3.name, tuned)
    assert sorted(report.comparisons) == ["dev", "fiscalqa_original"]


def test_refuses_different_questions(tmp_path: Path) -> None:
    tuned = _project(tmp_path)
    _runs(tmp_path, tuned)
    key = EmbedderSpec(name=str(tuned), revision=None).key
    _write(tmp_path, "dev", "dense", key, questions={"q1": "A"}, day=2)
    with pytest.raises(Refused, match="questions"):
        compare.build(tmp_path, BGE_M3.name, tuned)


def test_refuses_different_settings(tmp_path: Path) -> None:
    tuned = _project(tmp_path)
    _runs(tmp_path, tuned)
    key = EmbedderSpec(name=str(tuned), revision=None).key
    _write(tmp_path, "dev", "hybrid", key, day=2, seed=1)
    with pytest.raises(Refused, match="settings"):
        compare.build(tmp_path, BGE_M3.name, tuned)


def test_refuses_a_missing_tuned_run(tmp_path: Path) -> None:
    tuned = _project(tmp_path)
    _runs(tmp_path, tuned, skip=("dev", "hybrid+rerank+tuned"))
    with pytest.raises(Refused, match=r"no hybrid\+rerank\+tuned run on dev"):
        compare.build(tmp_path, BGE_M3.name, tuned)


def test_writes_the_file_without_an_absolute_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    tuned = _project(tmp_path)
    _runs(tmp_path, tuned)
    monkeypatch.chdir(tmp_path)
    compare.main(["--base", BGE_M3.name, "--tuned", str(tuned)])
    written = (tmp_path / compare.REPORT_PATH).read_text()
    assert str(tmp_path) not in written
    assert str(tmp_path.resolve()) not in written
    assert str(Path.home()) not in written
    note = json.loads(written)["note"]
    assert "development set" in note
    assert "H3 on the test split" in note
    assert "ceiling" in note
    assert "hybrid+rerank" in capsys.readouterr().out
