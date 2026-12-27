"""Base against tuned embedder on the open sets: `reports/finetune_dev.json`.

    python -m training.compare --base BAAI/bge-m3 --tuned .local/models/bge-m3-fiscal

Reads the latest clean retrieval run of each arm on `dev` and `fiscalqa_original`. The
confirmatory sets cannot be asked for: the splits are fixed, and no other run is opened.
"""

import argparse
import json
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from pydantic import BaseModel

from millesime.evals.aggregate import QuestionRecall
from millesime.evals.confirmatory import Refused
from millesime.evals.decisions import tuning_helps
from millesime.evals.runs import RunManifest
from millesime.index.spec import SPECS, EmbedderSpec
from millesime.report.figure import rounded, seed
from millesime.report.retrieval import found_at
from millesime.report.roles import RetrievalItem, read_items, read_manifest

REPORT_PATH = Path("reports/finetune_dev.json")
SPLITS = ("dev", "fiscalqa_original")
PAIRS = {
    "dense": ("dense", "dense"),
    "hybrid": ("hybrid", "hybrid"),
    "hybrid+rerank": ("hybrid+rerank", "hybrid+rerank+tuned"),
}
"""By name: the arm of the base run and the arm of the tuned run."""

_CUTS = (1, 5, 10)
_LOST_IDS_AT = (1, 5)
_STATE = "training_state.json"
_NOTE = (
    "dev is a development set and fiscalqa_original an open one: these figures describe the "
    "tuned model and confirm nothing. The confirmatory comparison is H3 on the test split. "
    "Dense recall@5 on dev is close to its ceiling. Recall is the mean over articles of "
    "per-article recall; lower and upper are one-sided 95% bootstrap bounds on the difference."
)


class At(BaseModel, frozen=True):
    """One cut: recall averaged per article first, gained and lost counted in questions."""

    base_recall: float
    tuned_recall: float
    difference: float
    lower: float
    upper: float
    seed: int
    gained: int
    lost: int
    lost_ids: tuple[str, ...] | None = None


class Comparison(BaseModel, frozen=True):
    arms: dict[str, str]
    runs: dict[str, str]
    git_commits: dict[str, str]
    questions: int
    articles: int
    at: dict[str, At]


class Training(BaseModel, frozen=True):
    recall_by_epoch: dict[int, float]
    kept_epoch: int
    steps: int
    seconds: float
    pairs: dict[str, int]
    tuned_key: str


class Report(BaseModel, frozen=True):
    note: str
    protocol_commit: str
    base_key: str
    tuned_key: str
    comparisons: dict[str, dict[str, Comparison]]
    training: Training


class _Point(BaseModel):
    epoch: int
    recall: float


class _State(BaseModel):
    history: list[_Point]
    step: int
    seconds: float


class _Splits(BaseModel):
    protocol_commit: str


class _Data(BaseModel):
    pairs: dict[str, int]


def _latest(root: Path, split: str, arm: str, embedder: str) -> tuple[RunManifest, Path]:
    """The newest run of a clean tree. The pattern keeps other splits from being opened."""
    found: list[tuple[RunManifest, Path]] = []
    for path in (root / "runs").glob(f"retrieval-*-{split}-{arm}-*/manifest.json"):
        manifest = read_manifest(path.parent)
        ran = (manifest.split, manifest.arm, manifest.model_ids[:1])
        if ran == (split, arm, (embedder,)) and not manifest.git_dirty:
            found.append((manifest, path.parent))
    if not found:
        raise Refused(f"there is no {arm} run on {split} with {embedder}")
    return max(found, key=lambda run: run[0].created_at)


def _asked(items: Sequence[RetrievalItem]) -> list[tuple[str, date, tuple[str, str]]]:
    return sorted((item.question_id, item.on, item.gold) for item in items)


def _settings(manifest: RunManifest) -> tuple[dict[str, str], int, tuple[str, ...]]:
    # The prompts hash is of the embedder's templates and the commit is only recorded: a
    # tuned model is always run later than its base.
    return manifest.dataset_sha256, manifest.seed, manifest.model_ids[1:]


def _at(
    base: list[QuestionRecall],
    tuned: list[QuestionRecall],
    k: int,
    at: int,
    *,
    ids: bool,
) -> At:
    before = {r.question_id: r for r in base}
    after = {r.question_id: r.found_article for r in tuned}
    questions = sorted(before)
    result = tuning_helps(
        [before[q].cid for q in questions],
        [after[q] for q in questions],
        [before[q].found_article for q in questions],
        k=k,
        seed=at,
    )
    lost = tuple(q for q in questions if before[q].found_article and not after[q])
    return At(
        base_recall=rounded(result.base_recall),
        tuned_recall=rounded(result.tuned_recall),
        difference=rounded(result.difference),
        lower=rounded(result.lower),
        upper=rounded(result.upper),
        seed=at,
        gained=sum(after[q] and not before[q].found_article for q in questions),
        lost=len(lost),
        lost_ids=lost if ids else None,
    )


def _compare(
    root: Path, split: str, pair: str, keys: tuple[str, str], protocol_commit: str
) -> Comparison:
    arms = PAIRS[pair]
    runs = [_latest(root, split, arm, key) for arm, key in zip(arms, keys, strict=True)]
    (first, base_at), (second, tuned_at) = runs
    if _settings(first) != _settings(second):
        raise Refused(f"{first.run_id} and {second.run_id} come from different settings")
    base = read_items(base_at, RetrievalItem)
    tuned = read_items(tuned_at, RetrievalItem)
    if _asked(base) != _asked(tuned):
        raise Refused(f"{first.run_id} and {second.run_id} cover different questions")
    cuts: dict[str, At] = {}
    for k in _CUTS:
        cuts[str(k)] = _at(
            found_at(base, k),
            found_at(tuned, k),
            k,
            seed(protocol_commit, f"finetune.{split}.{pair}.{k}"),
            ids=split == "dev" and k in _LOST_IDS_AT,
        )
    records = found_at(base, 1)
    return Comparison(
        arms={"base": arms[0], "tuned": arms[1]},
        runs={"base": first.run_id, "tuned": second.run_id},
        git_commits={"base": first.git_commit, "tuned": second.git_commit},
        questions=len(records),
        articles=len({r.cid for r in records}),
        at=cuts,
    )


def _training(root: Path, tuned: Path, tuned_key: str) -> Training:
    state = _State.model_validate_json((tuned / _STATE).read_bytes())
    data = _Data.model_validate_json((root / "training/manifest.json").read_bytes())
    # The rule of training.train: the untrained model is never kept, a tie goes to the earlier.
    trained = sorted((p for p in state.history if p.epoch), key=lambda p: p.epoch)
    if not trained:
        raise Refused("the training state holds no trained epoch")
    return Training(
        recall_by_epoch={p.epoch: p.recall for p in state.history},
        kept_epoch=max(trained, key=lambda p: p.recall).epoch,
        steps=state.step,
        seconds=round(state.seconds, 1),
        pairs=data.pairs,
        tuned_key=tuned_key,
    )


def build(root: Path, base: str, tuned: Path) -> Report:
    if not tuned.is_dir():
        raise Refused(f"{tuned.name} is not the directory of a tuned model")
    base_key = (SPECS.get(base) or EmbedderSpec(name=base, revision=None)).key
    # A directory's key is its own name and a digest of its weights, never its path.
    tuned_key = EmbedderSpec(name=str(tuned), revision=None).key
    splits = _Splits.model_validate_json((root / "data/splits/manifest.json").read_bytes())
    commit = splits.protocol_commit
    return Report(
        note=_NOTE,
        protocol_commit=commit,
        base_key=base_key,
        tuned_key=tuned_key,
        comparisons={
            split: {
                pair: _compare(root, split, pair, (base_key, tuned_key), commit) for pair in PAIRS
            }
            for split in SPLITS
        },
        training=_training(root, tuned, tuned_key),
    )


def table(report: Report) -> str:
    lines = [
        f"{'split':<18}{'pair':<15}{'k':>3}{'base':>8}{'tuned':>8}{'diff':>8}"
        f"{'bounds':>19}{'+':>5}{'-':>5}"
    ]
    for split, pairs in report.comparisons.items():
        for pair, comparison in pairs.items():
            for k, at in comparison.at.items():
                bounds = f"[{at.lower:+.3f}, {at.upper:+.3f}]"
                lines.append(
                    f"{split:<18}{pair:<15}{k:>3}{at.base_recall:>8.3f}{at.tuned_recall:>8.3f}"
                    f"{at.difference:>+8.3f}{bounds:>19}{at.gained:>5}{at.lost:>5}"
                )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare the tuned embedder on the open sets.")
    parser.add_argument("--base", required=True, help="the embedder it was tuned from")
    parser.add_argument("--tuned", type=Path, required=True, help="directory of the tuned model")
    arguments = parser.parse_args(argv)
    try:
        report = build(Path("."), arguments.base, arguments.tuned)
    except Refused as refusal:
        raise SystemExit(f"refused: {refusal}") from None
    REPORT_PATH.parent.mkdir(exist_ok=True)
    content = report.model_dump(mode="json", exclude_none=True)
    REPORT_PATH.write_text(json.dumps(content, indent=2) + "\n")
    print(table(report))
    print(report.note)


if __name__ == "__main__":
    main()
