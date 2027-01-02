"""The exploratory comparison with ordinary RAG, and the hard questions.

Added after the test set was opened: the figures are under `comparison.` and decide nothing.
Millésime is the system H2 picks, without the safety layer. The measure is `evals.amounts`.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import JsonValue

from millesime.abstain.gate import load_gate
from millesime.abstain.stored import apply_gate
from millesime.agent.common import MODEL
from millesime.bench.eligibility import FREEZE
from millesime.evals import amounts
from millesime.evals.aggregate import Rate, aggregate
from millesime.evals.cases import CaseScore
from millesime.report.corpus import Corpus
from millesime.report.figure import Figure, rounded, seed, share
from millesime.report.gold import Gold, load_gold
from millesime.report.roles import (
    EXPLORATORY_ROLES,
    BenchItem,
    ExploratorySplit,
    RoleError,
    Roles,
    one_challenge_run_each,
    read_items,
    read_manifest,
    system_directories,
)
from millesime.report.systems import winner
from millesime.schema import Answer

# Rows of every table and of the figure, in this order. "millesime" is the winner of H2.
ARM_NAMES = {
    "closed_book": "The model without the law",
    "current_text": "Ordinary RAG (today's text)",
    "current_text_told": "Ordinary RAG, told its text is today's",
    "millesime": "Millésime",
}
ARMS_SHOWN = tuple(ARM_NAMES)
WITH_AMOUNT: tuple[amounts.Measure, ...] = ("right", "wrong", "none")
WITHOUT_AMOUNT: tuple[amounts.Measure, ...] = ("shown", "not_shown")
ORDINARY = ("current_text", "current_text_told")
SINGLE = "Single search of the law on that date"
# Every claim of this arm is stamped with the day of its texts, and the protocol's score asks
# for the date of the question: it would count right answers as wrong.
UNSCORED = "current_text"
_SHARE = "share of questions"
_COUNT = "questions"
_REFUSALS_NAMING = "share of refusals whose reason names an amount in a gold unit"
_REFUSALS_GOLD = "share of those refusals that name a gold amount"
_DIFFERENCE = "paired bootstrap over cases, two-sided 95%"


@dataclass(frozen=True)
class _Arm:
    items: list[BenchItem]
    runs: tuple[str, ...]
    rows: list[amounts.Measured]


@dataclass(frozen=True)
class _Outcome:
    answer: Answer | None


@dataclass(frozen=True)
class _Gated:
    case_id: str
    outcomes: dict[str, _Outcome]


def arm_rows(h2: dict[str, JsonValue] | None) -> list[tuple[str, str]]:
    """(name, key) of each row of the comparison. The single dated search has its own only when
    Millésime is the agent."""
    rows = [(ARM_NAMES[arm], arm) for arm in ARMS_SHOWN]
    if h2 is not None and winner(h2) == "agent":
        rows.insert(ARMS_SHOWN.index("millesime"), (SINGLE, "other"))
    return rows


def comparison_figures(
    root: Path,
    roles: Roles,
    corpus: Corpus,
    protocol_commit: str,
    h2: dict[str, JsonValue] | None,
) -> dict[str, Figure]:
    figures: dict[str, Figure] = {}
    for split in EXPLORATORY_ROLES:
        _split(figures, root, roles, corpus, protocol_commit, h2, split)
    return figures


def _split(
    figures: dict[str, Figure],
    root: Path,
    roles: Roles,
    corpus: Corpus,
    protocol_commit: str,
    h2: dict[str, JsonValue] | None,
    split: ExploratorySplit,
) -> None:
    listed = dict(roles.exploratory.get(split, {}))
    for system in listed:
        if system not in EXPLORATORY_ROLES[split]:
            raise RoleError(
                f"{system} has no exploratory role on {split}: {EXPLORATORY_ROLES[split]}"
            )
    best = None if h2 is None else winner(h2)
    if split == "challenge_eval":
        one_challenge_run_each(root)
    if split == "test":
        registered = roles.systems.get("test", {})
        listed |= {s: ids[0] for s, ids in registered.items() if ids}
    if not listed:
        return
    gold = load_gold(split, root)
    if gold is None:
        raise RoleError(f"runs on {split} are listed, but there is no gold for it")
    current = amounts.still_in_force([*gold.cases], corpus, FREEZE)
    arms = {
        system: _arm(root, run_id, system, split, gold, current)
        for system, run_id in listed.items()
    }
    if best in arms:
        arms["millesime"] = arms[best]
    kinds = {case.case_id: case.notes.get("kind") for case in gold.cases}
    for name in ARMS_SHOWN:
        if (arm := arms.get(name)) is None:
            continue
        prefix = f"comparison.{split}.{name}"
        # Cases of the challenge set hold one question each, so its shares have an interval.
        _counts(figures, prefix, arm.rows, arm.runs, interval=split != "test")
        if split == "test":
            _detail(figures, prefix, arm, gold)
            _refusals(figures, prefix, arm, gold)
            if name != UNSCORED:
                _strict(figures, prefix, [item.score for item in arm.items], gold, arm.runs)
        elif name == "millesime":
            for kind in sorted({k for k in kinds.values() if k}):
                rows = [r for r in arm.rows if kinds[r.case_id] == kind]
                _counts(figures, f"{prefix}.kind.{kind}", rows, arm.runs, interval=True)
    if split == "challenge_eval" and best is not None and (arm := arms.get(_loser(best))):
        # Each system run is reported (PREREG section 9, item 14); the chart keeps the four.
        _counts(figures, f"comparison.{split}.other", arm.rows, arm.runs, interval=True)
    if split == "test" and "millesime" in arms:
        assert best is not None
        _others(figures, root, roles, corpus, gold, current, arms, best)
        for name in ORDINARY:
            if name in arms:
                _paired(figures, name, arms[name], arms["millesime"], protocol_commit)


def _loser(best: str) -> str:
    return "agent" if best == "single_pass" else "single_pass"


def _arm(
    root: Path,
    run_id: str,
    system: str,
    split: ExploratorySplit,
    gold: Gold,
    current: frozenset[str],
) -> _Arm:
    directory = system_directories(root, [run_id], system=system, split=split, model=MODEL)[0]
    if read_manifest(directory).dataset_sha256.get(f"{split}.jsonl") != gold.sha256:
        raise RoleError(f"{run_id} ran on other data than {split} holds now")
    items = read_items(directory, BenchItem)
    if sorted(i.case_id for i in items) != sorted(c.case_id for c in gold.cases):
        raise RoleError(f"{run_id} does not hold every case of {split} once")
    return _Arm(items, (run_id,), amounts.measured(items, gold.cases, current))


def _counts(
    figures: dict[str, Figure],
    prefix: str,
    rows: Sequence[amounts.Measured],
    runs: tuple[str, ...],
    *,
    interval: bool = False,
) -> None:
    found = amounts.counts(rows)
    for measures in (WITH_AMOUNT, WITHOUT_AMOUNT):
        n = sum(found.get(m, 0) for m in measures)
        if not n:
            continue
        for measure in measures:
            count = found.get(measure, 0)
            figures[f"{prefix}.{measure}"] = (
                share(count, n, runs)
                if interval
                else Figure(value=rounded(count / n), n=n, count=count, method=_SHARE, runs=runs)
            )


def _detail(figures: dict[str, Figure], prefix: str, arm: _Arm, gold: Gold) -> None:
    for category in sorted({r.category for r in arm.rows}):
        rows = [r for r in arm.rows if r.category == category]
        _counts(figures, f"{prefix}.category.{category}", rows, arm.runs)
    for word in ("in_force", "replaced"):
        rows = [r for r in arm.rows if r.validity == word]
        _counts(figures, f"{prefix}.validity.{word}", rows, arm.runs)


def _refusals(figures: dict[str, Figure], prefix: str, arm: _Arm, gold: Gold) -> None:
    found = amounts.refusals(arm.items, gold.cases)
    named = sum(r.names_amount for r in found)
    for name, count, n, method in (
        ("named", named, len(found), _REFUSALS_NAMING),
        ("gold", sum(r.names_gold for r in found), named, _REFUSALS_GOLD),
    ):
        figures[f"{prefix}.refusals.{name}"] = Figure(
            value=rounded(count / n) if n else None, n=n, count=count, method=method, runs=arm.runs
        )


def _strict(
    figures: dict[str, Figure],
    prefix: str,
    scores: Sequence[CaseScore],
    gold: Gold,
    runs: tuple[str, ...],
) -> None:
    """The protocol's own score, by the same scorer and judge as the registered arms."""
    overall = aggregate(scores, gold.cases).overall
    rates: tuple[tuple[str, Rate], ...] = (
        ("grounded", overall.grounded_accuracy),
        ("error_share", overall.error_share),
    )
    for name, rate in rates:
        figures[f"{prefix}.strict.{name}"] = share(rate.numerator, rate.denominator, runs)


def _others(
    figures: dict[str, Figure],
    root: Path,
    roles: Roles,
    corpus: Corpus,
    gold: Gold,
    current: frozenset[str],
    arms: dict[str, _Arm],
    best: str,
) -> None:
    """The system H2 did not pick, and the one it picked behind the safety layer."""
    loser = _loser(best)
    if (arm := arms.get(loser)) is not None:
        prefix = "comparison.test.other"
        _counts(figures, prefix, arm.rows, arm.runs)
        _strict(figures, prefix, [i.score for i in arm.items], gold, arm.runs)
        _refusals(figures, prefix, arm, gold)
    samples = roles.systems["test"][best]
    path = roles.gates.get(best)
    if path is None or len(samples) != 2:
        return
    directories = system_directories(root, samples, system=best, split="test")
    applied = apply_gate(load_gate(root / path), directories[0], directories[1], store=corpus)
    items = [
        _Gated(
            case.case_id,
            {q.question_id: _Outcome(applied.answers[q.question_id]) for q in case.questions},
        )
        for case in gold.cases
    ]
    rows = amounts.measured(items, gold.cases, current)
    _counts(figures, "comparison.test.safe", rows, tuple(samples))


def _paired(
    figures: dict[str, Figure], name: str, ordinary: _Arm, millesime: _Arm, protocol_commit: str
) -> None:
    runs = (*ordinary.runs, *millesime.runs)
    cells = amounts.paired_table(ordinary.rows, millesime.rows)
    n = sum(r.gold_in_force is not None for r in ordinary.rows)
    for first in WITH_AMOUNT:
        for second in WITH_AMOUNT:
            figures[f"comparison.test.pairs.{name}.{first}.{second}"] = Figure(
                value=cells.get((first, second), 0), n=n, method=_COUNT, runs=runs
            )
    measures: tuple[amounts.Measure, ...] = ("right", "wrong")
    for measure in measures:
        at = seed(protocol_commit, f"comparison.{name}.{measure}")
        found = amounts.difference(ordinary.rows, millesime.rows, measure, seed=at)
        low, high = found.interval(0.95)
        # When every resample gives the same, a width of zero would read as certainty.
        figures[f"comparison.test.difference.{name}.{measure}"] = Figure(
            value=rounded(found.estimate),
            n=n,
            interval=None if low == high else (rounded(low), rounded(high)),
            method=_DIFFERENCE,
            runs=runs,
        )
