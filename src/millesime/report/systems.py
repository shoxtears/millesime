"""H2, H4, H5 and the strata, from the listed system runs."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from pydantic import JsonValue

from millesime.abstain.gate import load_gate
from millesime.abstain.stored import apply_gate
from millesime.evals.aggregate import Rate, aggregate
from millesime.evals.cases import CaseScore
from millesime.evals.decisions import agent_worth_its_cost, safe_to_show
from millesime.evals.fiscalqa import FiscalResponse, load_nuggets, score_fiscalqa
from millesime.report.corpus import Corpus
from millesime.report.figure import UPPER, Figure, rounded, seed, share
from millesime.report.gold import Gold, load_gold
from millesime.report.roles import (
    SYSTEM_ROLES,
    BenchItem,
    FiscalItem,
    RoleError,
    Roles,
    read_items,
    read_manifest,
    system_directories,
)
from millesime.schema import BenchCase

SONNET = "claude-sonnet-5-6"
_GATED = ("single_pass", "agent")
_METRICS = (
    ("grounded", "grounded_accuracy"),
    ("coverage", "coverage"),
    ("refusal_rate", "refusal_rate"),
    ("ask_rate", "ask_rate"),
    ("over_refusal", "over_refusal"),
)


@dataclass
class Systems:
    figures: dict[str, Figure] = field(default_factory=dict[str, Figure])
    h2: dict[str, JsonValue] | None = None
    h4: dict[str, JsonValue] | None = None


@dataclass(frozen=True)
class _Run:
    directories: list[Path]
    samples: list[list[BenchItem]]

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(directory.name for directory in self.directories)


def system_report(
    root: Path, roles: Roles, corpus: Corpus, protocol_commit: str, data_dir: Path
) -> Systems:
    report = Systems()
    for split, listed in roles.systems.items():
        for system, run_ids in listed.items():
            _known(system)
            directories = system_directories(root, run_ids, system=system, split=split)
            if split == "fiscalqa":
                _fiscal(report, system, directories, data_dir)
    test = {
        system: _bench(root, run_ids, system, "test")
        for system, run_ids in roles.systems.get("test", {}).items()
    }
    if not test:
        return report
    gold = _gold(root, test.values())
    for system, run in test.items():
        _measure(report, f"system.test.{system}", _scores(run.samples[0]), gold, run.ids[:1])
        _strata(report, system, _scores(run.samples[0]), gold, run.ids[:1])
        _spend(report, system, run.samples[:1], run.ids[:1])
    _h2(report, test, protocol_commit)
    _safety(report, root, roles, test, gold, corpus)
    for system, run_ids in roles.sonnet.items():
        _known(system)
        directories = system_directories(root, run_ids, system=system, split="test", model=SONNET)
        samples = [read_items(d, BenchItem) for d in directories]
        _spend(report, f"{system}.sonnet", samples, tuple(run_ids))
        scores = _scores(samples[0])
        cases = {c.case_id for c in gold.cases}
        if not {s.case_id for s in scores} <= cases:
            raise RoleError(f"{run_ids[0]} holds cases that are not in the test split")
        kept = Gold([c for c in gold.cases if c.case_id in {s.case_id for s in scores}], "")
        _measure(report, f"system.sonnet.{system}", scores, kept, tuple(run_ids[:1]))
    return report


def _known(system: str) -> None:
    if system not in SYSTEM_ROLES:
        raise RoleError(f"unknown system role: {system}")


def _bench(root: Path, run_ids: Sequence[str], system: str, split: str) -> _Run:
    directories = system_directories(root, run_ids, system=system, split=split)
    return _Run(directories, [read_items(d, BenchItem) for d in directories])


def _gold(root: Path, runs: Iterable[_Run]) -> Gold:
    gold = load_gold("test", root)
    if gold is None:
        raise RoleError(
            "test runs are listed: run `python -m millesime.report gold --reason ...` once"
        )
    for run in runs:
        for directory in run.directories:
            if read_manifest(directory).dataset_sha256.get("test.jsonl") != gold.sha256:
                raise RoleError(f"{directory.name} ran on another test.jsonl than the gold extract")
    return gold


def _scores(items: Sequence[BenchItem]) -> list[CaseScore]:
    return [item.score for item in items]


def _measure(
    report: Systems, prefix: str, scores: Sequence[CaseScore], gold: Gold, runs: tuple[str, ...]
) -> None:
    """`aggregate` refuses a run that dropped or doubled a case."""
    metrics = aggregate(scores, gold.cases).overall
    for name, attribute in _METRICS:
        rate: Rate = getattr(metrics, attribute)
        report.figures[f"{prefix}.{name}"] = share(rate.numerator, rate.denominator, runs)
    errors = metrics.error_share
    report.figures[f"{prefix}.error_share"] = Figure(
        value=None if errors.value is None else rounded(errors.value),
        n=errors.denominator,
        count=errors.numerator,
        interval=None if errors.upper_bound is None else (None, rounded(errors.upper_bound)),
        method=UPPER,
        runs=runs,
    )
    for category, part in aggregate(scores, gold.cases).by_category.items():
        rate = part.grounded_accuracy
        report.figures[f"{prefix}.category.{category}"] = share(
            rate.numerator, rate.denominator, runs
        )


def _strata(
    report: Systems, system: str, scores: Sequence[CaseScore], gold: Gold, runs: tuple[str, ...]
) -> None:
    grounded = {score.case_id: score.grounded for score in scores}
    for dimension in ("change_kind", "refusal_kind", "wording"):
        groups: dict[str, list[BenchCase]] = {}
        for case in gold.cases:
            if value := case.notes.get(dimension):
                groups.setdefault(value, []).append(case)
        for value, cases in sorted(groups.items()):
            report.figures[f"strata.{system}.{dimension}.{value}"] = share(
                sum(grounded[c.case_id] for c in cases), len(cases), runs
            )


def _spend(
    report: Systems, name: str, samples: Sequence[Sequence[BenchItem]], runs: tuple[str, ...]
) -> None:
    """Per case. Two samples are counted in full, one after the other."""
    cost: dict[str, int] = {}
    latency: dict[str, int] = {}
    for items in samples:
        for item in items:
            cost[item.case_id] = cost.get(item.case_id, 0) + item.cost_nanousd
            latency[item.case_id] = latency.get(item.case_id, 0) + item.latency_ms
    report.figures[f"cost.{name}.median_usd"] = Figure(
        value=float(f"{np.median(list(cost.values())) / 1e9:.6g}"),
        n=len(cost),
        method="median cost per case, judge excluded",
        runs=runs,
    )
    report.figures[f"latency.{name}.p95_s"] = Figure(
        value=rounded(float(np.percentile(list(latency.values()), 95)) / 1000),
        n=len(latency),
        method="95th percentile of latency per case",
        runs=runs,
    )


def _h2(report: Systems, test: dict[str, _Run], commit: str) -> None:
    if "agent" not in test or "single_pass" not in test:
        return
    agent = {item.case_id: item for item in test["agent"].samples[0]}
    single = {item.case_id: item for item in test["single_pass"].samples[0]}
    if set(agent) != set(single):
        raise RoleError("the agent and the single pass ran on different cases")
    cases = sorted(agent)
    result = agent_worth_its_cost(
        [agent[c].score.grounded for c in cases],
        [single[c].score.grounded for c in cases],
        [agent[c].cost_nanousd / 1e9 for c in cases],
        [single[c].cost_nanousd / 1e9 for c in cases],
        seed=seed(commit, "h2"),
    )
    report.h2 = {
        **{
            k: float(f"{v:.6g}") if isinstance(v, float) else v
            for k, v in result.model_dump(mode="json").items()
        },
        "runs": [test["agent"].ids[0], test["single_pass"].ids[0]],
    }


def _safety(
    report: Systems,
    root: Path,
    roles: Roles,
    test: dict[str, _Run],
    gold: Gold,
    corpus: Corpus,
) -> None:
    """H4 for both systems; its verdict belongs to the winner of H2."""
    winner = None
    if report.h2 is not None:
        winner = "agent" if report.h2["verdict"] == "supported" else "single_pass"
    for system in _GATED:
        run, path = test.get(system), roles.gates.get(system)
        if run is None or path is None or len(run.directories) != 2:
            continue
        gate = load_gate(root / path)
        if gate.system != system:
            raise RoleError(f"{path} is the gate of {gate.system}, not of {system}")
        applied = apply_gate(gate, run.directories[0], run.directories[1], store=corpus)
        _measure(report, f"safety.{system}", applied.cases, gold, run.ids)
        _spend(report, f"{system}.final", run.samples, run.ids)
        if system == winner:
            errors = report.figures[f"safety.{system}.error_share"]
            assert errors.count is not None
            verdict = safe_to_show(errors.count, errors.n)
            coverage = report.figures[f"safety.{system}.coverage"]
            report.h4 = {
                **verdict.model_dump(mode="json"),
                "share": None if verdict.share is None else rounded(verdict.share),
                "upper_bound": None
                if verdict.upper_bound is None
                else rounded(verdict.upper_bound),
                "system": system,
                "coverage": coverage.value,
                "answerable": coverage.n,
                "runs": list(run.ids),
            }


def _fiscal(report: Systems, system: str, directories: Sequence[Path], data_dir: Path) -> None:
    """FiscalQA original: the public rubric over the stored text of each answer."""
    responses = [
        FiscalResponse(qid=i.qid, model=system, condition=system, response_text=i.response_text)
        for i in read_items(directories[0], FiscalItem)
    ]
    scored = score_fiscalqa(responses, nuggets=load_nuggets(data_dir)).questions
    report.figures[f"fiscalqa.{system}.strict"] = share(
        sum(q.strict for q in scored), len(scored), (directories[0].name,)
    )
