"""H2, H4, H5 and the strata, from the listed system runs."""

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from pydantic import JsonValue

from millesime.abstain.gate import Gate, calibrated_on, intact, issued_for, load_gate
from millesime.abstain.stored import apply_gate
from millesime.evals.aggregate import Rate, aggregate
from millesime.evals.cases import CaseScore
from millesime.evals.decisions import agent_worth_its_cost, safe_to_show
from millesime.evals.fiscalqa import FiscalResponse, load_nuggets, score_fiscalqa
from millesime.evals.power import DEV_DISCORDANCE, mcnemar_power
from millesime.evals.subset import first_cases
from millesime.report.corpus import Corpus
from millesime.report.figure import UPPER, Figure, rounded, seed, share
from millesime.report.gold import Gold, load_gold
from millesime.report.roles import (
    SYSTEM_ROLES,
    BenchItem,
    FiscalItem,
    GateEntry,
    RoleError,
    Roles,
    SpentItem,
    committed,
    permitted,
    read_items,
    read_manifest,
    system_directories,
)
from millesime.schema import BenchCase

SONNET = "claude-sonnet-5-6"
SONNET_CASES = 150
_GATED = ("single_pass", "agent")
STEPS = ("resolve_date", "plan", "search", "judge_evidence", "answer", "repair", "verify")
"""The nodes of a run, in the order they first happen."""
# What may differ between the winner's configuration and the run with the larger model.
_SONNET_APART = {"model", "cost_limit_usd", "first_cases", "sample", "gate"}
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
    scored: list[BenchItem]
    """Sample 0, the only one that is judged."""
    samples: list[list[SpentItem]]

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
        _sonnet_system(roles, report.h2)
        return report
    gold = _gold(root, test.values())
    for system, run in test.items():
        _measure(report, f"system.test.{system}", _scores(run.scored), gold, run.ids[:1])
        _strata(report, system, _scores(run.scored), gold, run.ids[:1])
        _spend(report, system, run.samples[:1], run.ids[:1])
        _per_question(report, system, run.scored, run.ids[:1])
        if system in _GATED:
            _step_times(report, system, run.scored, run.ids[:1])
    _h2(report, root, test, protocol_commit)
    _safety(report, root, roles, test, gold, corpus)
    if (system := _sonnet_system(roles, report.h2)) is not None:
        run_ids = roles.sonnet[system]
        directories = system_directories(
            root, run_ids, system=system, split="test", model=SONNET, first_cases=SONNET_CASES
        )
        _gold(root, [_Run(directories, [], [])])
        _as_winner(root, run_ids[0], test[system].ids[0])
        # One sample, without the safety layer: cost and accuracy are of the same answers.
        items = read_items(directories[0], BenchItem)
        first = set(first_cases(gold.cases, SONNET_CASES))
        if sorted(item.case_id for item in items) != sorted(first):
            raise RoleError(
                f"{run_ids[0]} does not hold exactly the first {len(first)} cases of the test split"
            )
        kept = Gold([c for c in gold.cases if c.case_id in first], gold.sha256)
        _spend(report, f"{system}.sonnet", [items], tuple(run_ids[:1]))
        _measure(report, f"system.sonnet.{system}", _scores(items), kept, tuple(run_ids[:1]))
    return report


def winner(h2: dict[str, JsonValue]) -> str:
    """The single pass unless H2 is supported."""
    return "agent" if h2["verdict"] == "supported" else "single_pass"


def _sonnet_system(roles: Roles, h2: dict[str, JsonValue] | None) -> str | None:
    """PREREG section 9, item 7: one run of one sample, by the winner of H2."""
    if not roles.sonnet:
        return None
    if len(roles.sonnet) > 1 or any(len(ids) != 1 for ids in roles.sonnet.values()):
        raise RoleError(f"the protocol allows one Sonnet run; listed: {roles.sonnet}")
    system = next(iter(roles.sonnet))
    if h2 is None:
        raise RoleError("a Sonnet run is listed before both sides of H2")
    if system != winner(h2):
        raise RoleError(f"the Sonnet run is of {system}; the winner of H2 is {winner(h2)}")
    return system


def _as_winner(root: Path, sonnet: str, winning: str) -> None:
    """A substitution of the model, so everything else must be as the winner ran it."""
    large = permitted(root, sonnet).model_dump(exclude=_SONNET_APART)
    small = permitted(root, winning).model_dump(exclude=_SONNET_APART)
    if differing := [name for name, value in large.items() if value != small[name]]:
        raise RoleError(
            f"{sonnet} differs from the winner of H2 in {', '.join(differing)}: "
            f"it is set up otherwise than {winning}"
        )


def power_figures(
    name: str, cases: int, share_differing: float, runs: tuple[str, ...]
) -> dict[str, Figure]:
    """For a true gain of one and of two points. No value means the gain is not possible."""
    figures: dict[str, Figure] = {}
    for points in (1, 2):
        power = mcnemar_power(cases, share_differing, points / 100)
        figures[f"power.h2.{name}.{points}pt"] = Figure(
            value=None if power is None else rounded(power),
            n=cases,
            method=f"one-sided exact McNemar at 5%, true gain {points} point(s), share of "
            f"differing cases {rounded(share_differing)}, their number binomial",
            runs=runs,
        )
    return figures


def _known(system: str) -> None:
    if system not in SYSTEM_ROLES:
        raise RoleError(f"unknown system role: {system}")


def _bench(root: Path, run_ids: Sequence[str], system: str, split: str) -> _Run:
    directories = system_directories(root, run_ids, system=system, split=split)
    scored = read_items(directories[0], BenchItem)
    others = [read_items(d, SpentItem) for d in directories[1:]]
    return _Run(directories, scored, [[*scored], *others])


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
    report: Systems, name: str, samples: Sequence[Sequence[SpentItem]], runs: tuple[str, ...]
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
    report.figures[f"latency.{name}.median_s"] = Figure(
        value=rounded(float(np.median(list(latency.values()))) / 1000),
        n=len(latency),
        method="median latency per case",
        runs=runs,
    )
    report.figures[f"latency.{name}.p95_s"] = Figure(
        value=rounded(float(np.percentile(list(latency.values()), 95)) / 1000),
        n=len(latency),
        method="95th percentile of latency per case",
        runs=runs,
    )


def _per_question(
    report: Systems, system: str, items: Sequence[BenchItem], runs: tuple[str, ...]
) -> None:
    """Latency of one sample per question, beside the figures per case."""
    latency = [outcome.latency_ms for item in items for outcome in item.outcomes.values()]
    if not latency:
        return
    for name, value, method in (
        ("question_median_s", np.median(latency), "median latency per question"),
        ("question_p95_s", np.percentile(latency, 95), "95th percentile of latency per question"),
    ):
        report.figures[f"latency.{system}.{name}"] = Figure(
            value=rounded(float(value) / 1000), n=len(latency), method=method, runs=runs
        )


def _step_times(
    report: Systems, system: str, items: Sequence[BenchItem], runs: tuple[str, ...]
) -> None:
    """The recorded time of each step: its share of the total, and its mean over all questions,
    those that never took the step included."""
    outcomes = [outcome for item in items for outcome in item.outcomes.values()]
    spent: dict[str, int] = {}
    for outcome in outcomes:
        for step in outcome.steps:
            spent[step.node] = spent.get(step.node, 0) + step.latency_ms
    total = sum(spent.values())
    if not total:
        return
    for node, latency in spent.items():
        key = f"steps.test.{system}.{node}"
        report.figures[key] = Figure(
            value=rounded(latency / total),
            n=len(outcomes),
            method="share of the recorded time of all steps",
            runs=runs,
        )
        report.figures[f"{key}.mean_s"] = Figure(
            value=rounded(latency / len(outcomes) / 1000),
            n=len(outcomes),
            method="mean recorded seconds per question",
            runs=runs,
        )


def _h2(report: Systems, root: Path, test: dict[str, _Run], commit: str) -> None:
    if "agent" not in test or "single_pass" not in test:
        return
    # The gate and the call budget belong to the system.
    apart = {"system", "cost_limit_usd", "sample", "gate", "max_calls"}
    sides = {
        json.dumps(permitted(root, run_id).model_dump(exclude=apart), sort_keys=True)
        for system in ("agent", "single_pass")
        for run_id in test[system].ids
    }
    if len(sides) != 1:
        raise RoleError(
            "the two sides of H2 differ in more than the system and its cost limit: "
            + " and ".join(sorted(sides))
        )
    agent = {item.case_id: item for item in test["agent"].scored}
    single = {item.case_id: item for item in test["single_pass"].scored}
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
    _paired(report, agent, single, (test["agent"].ids[0], test["single_pass"].ids[0]))


def _paired(
    report: Systems,
    agent: dict[str, BenchItem],
    single: dict[str, BenchItem],
    runs: tuple[str, ...],
) -> None:
    """How often each side was grounded on the same case, and the power that follows."""
    pairs = [(agent[c].score.grounded, single[c].score.grounded) for c in agent]
    for name, outcome in (
        ("both", (True, True)),
        ("only_agent", (True, False)),
        ("only_single", (False, True)),
        ("neither", (False, False)),
    ):
        count = pairs.count(outcome)
        report.figures[f"h2.pairs.{name}"] = Figure(
            value=count, n=len(pairs), method="paired outcomes over the test cases", runs=runs
        )
    differing = sum(a != b for a, b in pairs)
    report.figures["h2.pairs.differ"] = share(differing, len(pairs), runs)
    report.figures |= power_figures("dev", len(pairs), DEV_DISCORDANCE, runs)
    report.figures |= power_figures("test", len(pairs), differing / len(pairs), runs)


def _safety(
    report: Systems,
    root: Path,
    roles: Roles,
    test: dict[str, _Run],
    gold: Gold,
    corpus: Corpus,
) -> None:
    """H4 for both systems; its verdict belongs to the winner of H2."""
    best = None
    if report.h2 is not None:
        best = winner(report.h2)
    for system in _GATED:
        run, path = test.get(system), roles.gates.get(system)
        if run is None or path is None or len(run.directories) != 2:
            continue
        gate = load_gate(root / path)
        _check_gate(root, path, gate, system, run)
        applied = apply_gate(gate, run.directories[0], run.directories[1], store=corpus)
        _measure(report, f"safety.{system}", applied.cases, gold, run.ids)
        _spend(report, f"{system}.final", run.samples, run.ids)
        if system == best:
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


def _check_gate(root: Path, path: str, gate: Gate, system: str, test: _Run) -> None:
    """The gate is the listed one and was calibrated on what the test runs ran."""
    if not issued_for(gate, system):
        raise RoleError(f"{path} is the gate of {gate.system}, not of {system}")
    listed = [GateEntry.model_validate(e) for e in committed(root, "gates")]
    if not intact(gate, gate.version) or [e for e in listed if e.system == system] != [
        GateEntry(system=system, version=gate.version)
    ]:
        raise RoleError(f"{path} is not the one gate listed for {system} in data/confirmatory.json")
    ran = [permitted(root, run_id) for run_id in test.ids]
    if {c.gate for c in ran} != {gate.version}:
        raise RoleError(f"the test runs of {system} were not listed with the gate {gate.version}")
    if not calibrated_on(gate, ran):
        raise RoleError(f"the gate of {system} was calibrated on runs set up otherwise")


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
