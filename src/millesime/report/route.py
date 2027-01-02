"""The route, replayed from stored runs: the single pass answers first, the agent only when that
path refuses or its answer fails the program check. No model is called.

The rule is fixed. The stored outcome of sample 0 of the single pass stands when it asks back, or
answers and `verify` finds no violation. Otherwise the stored outcome of the agent stands,
whatever it is, and the question costs both, less the agent's reading of the date: the two
systems read it the same way and the route reads it once.

`python -m millesime.report route --split S` writes the section of S into `reports/route.json`.
The test split and the hard questions are replayed once, with a reason. `--again` replays one of
them on purpose.
"""

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Literal, get_args

import numpy as np

from millesime.abstain.features import checked
from millesime.agent.outcome import Outcome
from millesime.evals import amounts
from millesime.evals.cases import QuestionScore, ReasonCode
from millesime.evals.stats import mcnemar_exact
from millesime.report import sections
from millesime.report.corpus import Corpus
from millesime.report.figure import Figure, rounded
from millesime.report.roles import BenchItem, RoleError, load_roles, one_challenge_run_each
from millesime.report.sections import Replay, Section

ROUTE_PATH = Path("reports/route.json")
Split = Literal["dev", "calibration", "test", "challenge_eval"]
SPLITS: tuple[Split, ...] = get_args(Split)
ONCE_ONLY: tuple[Split, ...] = ("test", "challenge_eval")
"""Already opened sets: replayed once, and the reason is kept."""
PATHS = ("single_pass", "agent", "route")
Why = Literal["refuse", "no_answer", "violation"]
WHY: tuple[Why, ...] = get_args(Why)
ERROR_KINDS: dict[str, frozenset[ReasonCode]] = {
    "condition": frozenset({ReasonCode.CONDITION_CONTRADICTS}),
    "amount": frozenset(
        {ReasonCode.WRONG_QUANTITY, ReasonCode.WRONG_UNIT, ReasonCode.UNREADABLE_AMOUNT}
    ),
    "source": frozenset({ReasonCode.WRONG_VERSION, ReasonCode.QUOTE_NOT_IN_VERSION}),
    "unsupported": frozenset({ReasonCode.UNSUPPORTED}),
}
OTHER_KIND = "other"
"""An answer shown where none was due, which has no reason of the kinds above."""
_KIND_METHOD = "cases with an error of this kind; a case may count under several kinds"


@dataclass(frozen=True)
class _Taken:
    """What one path did with one question."""

    answered: Outcome
    score: QuestionScore
    latency_ms: int
    cost_nanousd: int


@dataclass(frozen=True)
class _Item:
    case_id: str
    outcomes: Mapping[str, Outcome]


def escalation(outcome: Outcome, store: Corpus) -> Why | None:
    """Why the single pass's outcome is not final; None when it is."""
    answer = outcome.answer
    if answer is None:
        return "no_answer"
    if answer.action == "refuse":
        return "refuse"
    if answer.action == "ask":
        return None
    if not outcome.question and not any(step.node == "verify" for step in outcome.steps):
        raise RoleError("a stored outcome has no question and no check: it cannot be checked now")
    return "violation" if checked(outcome, store).violations else None


def replay(split: Split, *, root: Path, corpus: Corpus) -> Replay:
    """Single pass, agent and route over the stored sample 0 of `split`."""
    runs = _runs(root, split)
    gold = sections.gold_of(split, root)
    cases = {case.case_id: case for case in gold.cases}
    items: dict[str, dict[str, BenchItem]] = {
        system: {
            item.case_id: item
            for item in sections.stored_items(root, run_id, system=system, split=split, gold=gold)
        }
        for system, run_id in runs.items()
    }

    taken: dict[str, dict[str, dict[str, _Taken]]] = {path: {} for path in PATHS}
    why: Counter[Why] = Counter()
    for case_id, case in cases.items():
        one, two = items["single_pass"][case_id], items["agent"][case_id]
        scores = [{q.question_id: q for q in item.score.questions} for item in (one, two)]
        for path in PATHS:
            taken[path][case_id] = {}
        for question in case.questions:
            key = question.question_id
            single = _taken(one.outcomes[key], scores[0][key])
            agent = _taken(two.outcomes[key], scores[1][key])
            reason = escalation(single.answered, corpus)
            route = single
            if reason is not None:
                why[reason] += 1
                dates = [s for s in agent.answered.steps if s.node == "resolve_date"]
                route = _Taken(
                    agent.answered,
                    agent.score,
                    single.latency_ms + agent.latency_ms - sum(s.latency_ms for s in dates),
                    single.cost_nanousd + agent.cost_nanousd - sum(s.cost_nanousd for s in dates),
                )
            for path, chosen in zip(PATHS, (single, agent, route), strict=True):
                taken[path][case_id][key] = chosen

    figures: dict[str, Figure] = {}
    full: dict[str, dict[str, bool]] = {}
    for path in PATHS:
        used = (runs["single_pass"], runs["agent"]) if path == "route" else (runs[path],)
        measured = amounts.measured(
            [
                _Item(case_id, {q: t.answered for q, t in of.items()})
                for case_id, of in taken[path].items()
            ],
            gold.cases,
            (),
        )
        _amounts(figures, path, measured, used)
        full[path] = _cases(figures, path, taken[path], used)
        _spend(figures, path, taken[path], used)

    both = (runs["single_pass"], runs["agent"])
    questions = sum(len(case.questions) for case in gold.cases)
    for name, count in (("", sum(why.values())), *((f".{w}", why[w]) for w in WHY)):
        figures[f"route.escalated{name}"] = _part(
            count,
            questions,
            "questions that went on to the agent, by what the single pass did",
            both,
        )
    for name, first, second in (
        ("only_route_right", "route", "agent"),
        ("only_agent_right", "agent", "route"),
    ):
        count = sum(full[first][c] and not full[second][c] for c in cases)
        figures[f"route.{name}"] = _part(
            count, len(cases), "cases fully right on one side only", both
        )
    _errors(figures, taken, both)
    return Replay(runs=runs, figures=figures)


def _errors(
    figures: dict[str, Figure],
    taken: Mapping[str, Mapping[str, Mapping[str, _Taken]]],
    runs: tuple[str, ...],
) -> None:
    """How the cases with an error differ between the route and the agent, and what they are."""
    failed = {
        path: {c: any(t.score.error for t in of.values()) for c, of in taken[path].items()}
        for path in ("route", "agent")
    }
    route, agent = failed["route"], failed["agent"]
    n = len(route)
    only_route = {c for c in route if route[c] and not agent[c]}
    only_agent = {c for c in route if agent[c] and not route[c]}
    for name, count in (
        ("only_route_error", len(only_route)),
        ("only_agent_error", len(only_agent)),
        ("both_error", sum(route[c] and agent[c] for c in route)),
    ):
        figures[f"route.{name}"] = _part(count, n, "cases with an error, by who errs", runs)
    figures["route.error_mcnemar_p"] = Figure(
        value=rounded(mcnemar_exact(list(route.values()), [agent[c] for c in route])),
        n=n,
        method="exact two-sided McNemar on the cases with an error, route against agent",
        runs=runs,
    )
    kinds = {
        path: {
            c: {kind for t in of.values() if t.score.error for kind in _kinds(t.score)}
            for c, of in taken[path].items()
        }
        for path in ("route", "agent")
    }
    for kind in (*ERROR_KINDS, OTHER_KIND):
        for path in ("route", "agent"):
            count = sum(kind in found for found in kinds[path].values())
            figures[f"{path}.error_kind.{kind}"] = _part(count, n, _KIND_METHOD, runs)
        count = sum(kind in kinds["route"][c] for c in only_route)
        figures[f"route.only_route_error.kind.{kind}"] = _part(count, n, _KIND_METHOD, runs)


def _kinds(score: QuestionScore) -> set[str]:
    codes = {reason.code for reason in score.reasons}
    return {kind for kind, of in ERROR_KINDS.items() if codes & of} or {OTHER_KIND}


def _runs(root: Path, split: Split) -> dict[str, str]:
    roles = load_roles(root)
    if split == "challenge_eval":
        one_challenge_run_each(root)
        listed = dict(roles.exploratory.get(split, {}))
    else:
        listed = {s: ids[0] for s, ids in roles.systems.get(split, {}).items() if ids}
    missing = [s for s in ("single_pass", "agent") if s not in listed]
    if missing:
        raise RoleError(f"no run of {' and '.join(missing)} is listed on {split}")
    return {s: listed[s] for s in ("single_pass", "agent")}


def _taken(outcome: Outcome, score: QuestionScore) -> _Taken:
    return _Taken(outcome, score, outcome.latency_ms, outcome.cost_nanousd)


def _part(count: int, n: int, method: str, runs: tuple[str, ...]) -> Figure:
    return Figure(
        value=rounded(count / n) if n else None, n=n, count=count, method=method, runs=runs
    )


def _amounts(
    figures: dict[str, Figure], path: str, rows: list[amounts.Measured], runs: tuple[str, ...]
) -> None:
    found = amounts.counts(rows)
    measures: tuple[amounts.Measure, ...] = ("right", "wrong", "none")
    n = sum(found.get(m, 0) for m in measures)
    if not n:
        return
    for measure in measures:
        figures[f"{path}.{measure}"] = _part(
            found.get(measure, 0), n, "share of questions with a gold amount", runs
        )


def _cases(
    figures: dict[str, Figure],
    path: str,
    cases: Mapping[str, Mapping[str, _Taken]],
    runs: tuple[str, ...],
) -> dict[str, bool]:
    """A case from its questions' scores, combined as `score_case` does. Returns, by case,
    whether it is fully right."""
    full = {c: all(t.score.grounded for t in of.values()) for c, of in cases.items()}
    for name, count in (
        ("cases_right", sum(full.values())),
        ("cases_shown", sum(any(t.score.shown for t in of.values()) for of in cases.values())),
        ("cases_error", sum(any(t.score.error for t in of.values()) for of in cases.values())),
    ):
        figures[f"{path}.{name}"] = _part(count, len(cases), "share of cases", runs)
    return full


def _spend(
    figures: dict[str, Figure],
    path: str,
    cases: Mapping[str, Mapping[str, _Taken]],
    runs: tuple[str, ...],
) -> None:
    questions = [t for of in cases.values() for t in of.values()]
    groups = (
        ("question", [[t] for t in questions]),
        ("case", [[*of.values()] for of in cases.values()]),
    )
    for unit, of in groups:
        seconds = [sum(t.latency_ms for t in group) / 1000 for group in of]
        usd = [sum(t.cost_nanousd for t in group) / 1e9 for group in of]
        for name, value, method in (
            ("median_s", np.median(seconds), f"median latency per {unit}"),
            ("p95_s", np.percentile(seconds, 95), f"95th percentile of latency per {unit}"),
        ):
            figures[f"{path}.{unit}_{name}"] = Figure(
                value=rounded(float(value)), n=len(of), method=method, runs=runs
            )
        figures[f"{path}.{unit}_median_usd"] = Figure(
            value=float(f"{np.median(usd):.6g}"),
            n=len(of),
            method=f"median cost per {unit}, judge excluded",
            runs=runs,
        )
    figures[f"{path}.total_usd"] = Figure(
        value=float(f"{sum(t.cost_nanousd for t in questions) / 1e9:.6g}"),
        n=len(questions),
        method="total cost of the questions, judge excluded",
        runs=runs,
    )


def route_figures(root: Path) -> dict[str, Figure]:
    """The committed sections as `route.<split>.<path>.<measure>`."""
    return sections.section_figures(root, ROUTE_PATH, "route")


def route_problems(root: Path, *, corpus: Corpus) -> list[str]:
    replays = {split: partial(replay, split, root=root, corpus=corpus) for split in SPLITS}
    return sections.section_problems(root, ROUTE_PATH, replays)


def write_section(
    split: Split, reason: str | None, *, root: Path, corpus: Corpus, again: bool = False
) -> Section:
    return sections.write_section(
        root,
        ROUTE_PATH,
        split,
        reason,
        closed=split in ONCE_ONLY,
        again=again,
        runs=lambda: _runs(root, split),
        replayed=lambda: replay(split, root=root, corpus=corpus),
    )


def counts_text(split: Split, section: Replay) -> str:
    """Counts only: safe to print for a closed split."""
    return "\n".join(
        f"{split} {key}: {figure.count}/{figure.n}"
        for key, figure in section.figures.items()
        if figure.count is not None
    )
