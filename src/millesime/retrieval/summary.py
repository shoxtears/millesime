"""The dev report and the three choices, from run records: `python -m millesime.retrieval.summary`.

Writes `reports/retrieval_dev.json` and `reports/choices.json` from the latest clean run of
each arm under `runs/`. No figure is typed in by hand. Once a model is tuned,
`--tuned DIRECTORY --tuned-from NAME` adds it; the choices already made must stay as they are.
"""

import argparse
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

from pydantic import BaseModel, JsonValue, TypeAdapter

from millesime.evals.aggregate import RankedVersion, Rankings, question_recall
from millesime.evals.confirmatory import Refused
from millesime.evals.decisions import h3_cutoff
from millesime.evals.runs import RunManifest
from millesime.index.spec import BGE_M3, SPECS, EmbedderSpec
from millesime.retrieval.arms import ARMS
from millesime.retrieval.evaluate import REPORT_PATH, Query, cases_of, recall_table

CHOICES_PATH = Path("reports/choices.json")
_DEFAULT_ARM = "hybrid+rerank"
# Two points of recall@5, as the brief puts the bar for leaving bge-m3.
_MARGIN = 0.02
_COST_KEYS = ("article@1", "article@5", "version@1", "version@5")
_DATE_COST = "cost of date errors (gold minus resolved, questions found)"

_CHOICES = TypeAdapter(dict[str, JsonValue])
_REPORT = TypeAdapter(dict[str, dict[str, JsonValue]])


class _Item(BaseModel):
    question_id: str
    stratum: str
    on: date
    gold: tuple[str, str]
    ranked: tuple[tuple[str, str], ...]
    change_kind: str = ""
    side: str = ""
    searched: date | None = None


@dataclass(frozen=True)
class Run:
    manifest: RunManifest
    items: list[_Item]

    @property
    def embedder(self) -> str | None:
        models = [m for m in self.manifest.model_ids if "rerank" not in m]
        return models[0] if models else None

    @property
    def label(self) -> str:
        return f"{self.manifest.arm} [{self.embedder}]" if self.embedder else self.manifest.arm

    @property
    def queries(self) -> list[Query]:
        return [
            Query(
                i.question_id,
                "",
                i.on,
                i.gold[0],
                i.gold[1],
                i.stratum,
                change_kind=i.change_kind,
                side=i.side,
            )
            for i in self.items
        ]

    @property
    def rankings(self) -> Rankings:
        return {
            (i.question_id, i.on): [RankedVersion(cid=c, version_id=v) for c, v in i.ranked]
            for i in self.items
        }


Runs = Mapping[tuple[str, str], Run]
"""By split and label."""


def latest_runs(root: Path = Path(".")) -> dict[tuple[str, str], Run]:
    """The newest retrieval run of a clean tree for each split and label."""
    found: dict[tuple[str, str], Run] = {}
    for path in sorted((root / "runs").glob("retrieval-*/manifest.json")):
        manifest = RunManifest.model_validate_json(path.read_bytes())
        if manifest.git_dirty:
            continue
        content = (path.parent / manifest.results_path).read_bytes()
        run = Run(manifest, [_Item.model_validate_json(x) for x in content.split(b"\n") if x])
        key = (manifest.split, run.label)
        if key not in found or found[key].manifest.created_at < manifest.created_at:
            found[key] = run
    return found


def _breakdown(
    queries: Sequence[Query], rankings: Rankings, stratum: Callable[[Query], str]
) -> dict[str, JsonValue]:
    kept = [replace(q, stratum=stratum(q)) for q in queries if stratum(q)]
    table = recall_table(kept, rankings) if kept else {}
    return {name: {**row} for name, row in table.items() if name != "all"}


def _entry(run: Run) -> dict[str, JsonValue]:
    queries, rankings = run.queries, run.rankings
    manifest = run.manifest
    entry: dict[str, JsonValue] = {
        "run_id": manifest.run_id,
        "git_commit": manifest.git_commit,
        "latency_s": {"p50": manifest.latency_p50_s, "p95": manifest.latency_p95_s},
        "recall": {name: {**row} for name, row in recall_table(queries, rankings).items()},
    }
    if any(q.change_kind for q in queries):
        entry["by_change_kind"] = _breakdown(queries, rankings, lambda q: q.change_kind)
        # One side at a time: each is then a question of its own.
        by_side: dict[str, JsonValue] = {}
        for side in sorted({f"{q.stratum} {q.side}" for q in queries if q.side}):
            of = [q for q in queries if f"{q.stratum} {q.side}" == side]
            by_side[side] = {**recall_table(of, rankings)["all"]}
        entry["by_side"] = by_side
    return entry


def _overall(run: Run, key: str) -> tuple[int, int]:
    counted = recall_table(run.queries, run.rankings)["all"][key]
    assert isinstance(counted, dict)
    found, of = counted["found"], counted["of"]
    assert isinstance(found, int)
    assert isinstance(of, int)
    return found, of


def summarise(runs: Runs) -> dict[str, dict[str, JsonValue]]:
    report = {f"{split}: {label}": _entry(run) for (split, label), run in sorted(runs.items())}
    cost: dict[str, JsonValue] = {}
    resolution: dict[str, JsonValue] = {}
    for (split, label), gold in sorted(runs.items()):
        read = runs.get((f"{split}_resolved", label))
        if read is None:
            continue
        cost[label] = {key: _overall(gold, key)[0] - _overall(read, key)[0] for key in _COST_KEYS}
        resolution = {
            "gold dates": len(read.items),
            "read exactly": sum(i.searched == i.on for i in read.items),
            "another date searched": sum(
                i.searched is not None and i.searched != i.on for i in read.items
            ),
            "no date read": sum(i.searched is None for i in read.items),
        }
    if cost:
        report[_DATE_COST] = cost
        report["date resolution"] = resolution
    return report


def _counted(found: tuple[int, int]) -> dict[str, JsonValue]:
    return {"found": found[0], "of": found[1]}


def choices(
    runs: Runs,
    *,
    tuned: tuple[Path, str] | None = None,
    previous: Mapping[str, JsonValue] | None = None,
) -> dict[str, JsonValue]:
    """The rules of the second round of Task 9, applied in order to the dev runs.

    `tuned` is the directory of a tuned model and the name of the model it was trained from;
    `previous` the choices on file, which no later run may change.
    """
    dev = [run for (split, _), run in sorted(runs.items()) if split == "dev"]
    # A tuned model is never a candidate for the base.
    dense = {
        run.embedder: run
        for run in dev
        if run.manifest.arm == "dense" and run.embedder and run.embedder.split("@")[0] in SPECS
    }
    recall = {key: _overall(run, "article@5") for key, run in dense.items()}
    bge = next(key for key in dense if key.startswith(f"{BGE_M3.name}@"))
    best = max(recall, key=lambda key: recall[key][0])
    # In whole questions, so that a difference of exactly two points is not lost to rounding.
    gain = recall[best][0] - recall[bge][0]
    base = best if gain >= _MARGIN * recall[bge][1] - 1e-9 else bge

    chosen = dense[base]
    records = question_recall(cases_of(chosen.queries), chosen.rankings, 5)
    cutoff = h3_cutoff([r.cid for r in records], [r.found_article for r in records])

    arms = {run.manifest.arm: run for run in dev if run.embedder in (None, base)}
    scores = {arm: _overall(run, "article@5") for arm, run in arms.items()}
    shipped = _DEFAULT_ARM
    for arm in ARMS:
        if arm in scores and scores[arm][0] > scores[shipped][0]:
            shipped = arm

    made: dict[str, JsonValue] = {
        "base_embedder": base,
        "h3_k": cutoff.k,
        "shipped_arm": shipped,
    }
    previous = previous or {}
    for name, value in made.items():
        if previous and previous.get(name) != value:
            raise Refused(f"{name} was chosen as {previous.get(name)!r}, these runs give {value!r}")
    tuned_embedder = previous.get("tuned_embedder")
    tuned_from = previous.get("tuned_from")
    if tuned is not None:
        directory, source = tuned
        spec = SPECS.get(source)
        if spec is None or spec.key != base:
            raise Refused(f"the tuned model must come from the base embedder {base}, not {source}")
        if not directory.is_dir():
            raise Refused(f"{directory} is not the directory of a tuned model")
        tuned_embedder = EmbedderSpec(name=str(directory), revision=None).key
        tuned_from = base

    return {
        **made,
        "tuned_embedder": tuned_embedder,
        "tuned_from": tuned_from,
        "figures": {
            "base_embedder": {
                "rule": "article recall@5 of dense on dev; under 2 points apart, bge-m3",
                "article@5": {key: _counted(value) for key, value in recall.items()},
                "runs": {key: run.manifest.run_id for key, run in dense.items()},
            },
            "h3_k": {
                "rule": "h3_cutoff of PREREG section 5 on the chosen dense run",
                "recall_at_5_over_articles": round(cutoff.recall_at_5, 4),
                "articles": cutoff.articles,
                "questions": cutoff.questions,
                "run": chosen.manifest.run_id,
            },
            "shipped_arm": {
                "rule": "hybrid+rerank unless another arm has strictly higher article recall@5",
                "article@5": {arm: _counted(value) for arm, value in scores.items()},
                "latency_p50_s": {arm: r.manifest.latency_p50_s for arm, r in arms.items()},
                "latency_p95_s": {arm: r.manifest.latency_p95_s for arm, r in arms.items()},
                "runs": {arm: run.manifest.run_id for arm, run in arms.items()},
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the dev report and the choices.")
    parser.add_argument("--tuned", type=Path, help="directory of the tuned model")
    parser.add_argument("--tuned-from", choices=sorted(SPECS), help="the model it was tuned from")
    arguments = parser.parse_args()
    directory: Path | None = arguments.tuned
    source: str | None = arguments.tuned_from
    if (directory is None) != (source is None):
        parser.error("--tuned and --tuned-from go together")
    runs = latest_runs()
    report = summarise(runs)
    # The comparison against HNSW comes from its own command and is kept.
    old = _REPORT.validate_json(REPORT_PATH.read_bytes()) if REPORT_PATH.exists() else {}
    report |= {k: v for k, v in old.items() if k.startswith("exact against")}
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n")
    previous = _CHOICES.validate_json(CHOICES_PATH.read_bytes()) if CHOICES_PATH.exists() else None
    try:
        chosen = choices(
            runs,
            tuned=(directory, source) if directory and source else None,
            previous=previous,
        )
    except Refused as refusal:
        raise SystemExit(f"refused: {refusal}") from None
    CHOICES_PATH.write_text(json.dumps(chosen, indent=2) + "\n")
    print(json.dumps({k: v for k, v in chosen.items() if k != "figures"}))


if __name__ == "__main__":
    main()
