"""Does a run show the right amount, a wrong one, or none.

The measure of the exploratory comparison with ordinary RAG. It is lenient on purpose: only the
value and the unit of an amount count, not the version, date, quote or condition a claim names.
It decides none of the hypotheses of the protocol.

A refusal counts as no answer also when its reason names an amount: the rule was fixed before
the runs. `refusals` counts those.
"""

from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Literal, Protocol

from millesime.answer.verifier import Versions
from millesime.evals.stats import Bootstrap, cluster_bootstrap
from millesime.quantities import find_quantities, parse_quantity, same_quantity
from millesime.schema import Answer, BenchCase, Category, GoldProposition

Measure = Literal["right", "wrong", "none", "shown", "not_shown"]
"""The first three for a question with a gold amount, the last two for one without."""
Validity = Literal["in_force", "replaced"]


class Answered(Protocol):
    """What is read of a stored `millesime.agent.outcome.Outcome`."""

    @property
    def answer(self) -> Answer | None: ...


class Item(Protocol):
    """What is read of a stored record of a case (`millesime.report.roles.BenchItem`)."""

    @property
    def case_id(self) -> str: ...

    @property
    def outcomes(self) -> Mapping[str, Answered]: ...


@dataclass(frozen=True)
class Measured:
    """One question of one run."""

    case_id: str
    question_id: str
    category: Category
    measure: Measure
    gold_in_force: bool | None
    """Whether the gold version is still in force today, for a comparison the later one; None
    for a question without a gold amount."""

    @property
    def validity(self) -> Validity | None:
        """None also for a comparison: it asks for two dates, whose texts can differ in this."""
        if self.gold_in_force is None or self.category == "comparison":
            return None
        return "in_force" if self.gold_in_force else "replaced"


def measure(answer: Answer | None, gold: Sequence[GoldProposition]) -> Measure:
    """A refusal, a question back and no usable reply all show nothing, whatever a reason says."""
    shown = answer is not None and answer.action == "answer"
    if not gold:
        return "shown" if shown else "not_shown"
    if answer is None or not shown:
        return "none"
    stated = [parse_quantity(claim.value, claim.unit) for claim in answer.claims]
    for proposition in gold:
        wanted = parse_quantity(proposition.value, proposition.unit)
        if wanted is None:
            raise ValueError(f"unreadable gold amount: {proposition.value!r} {proposition.unit}")
        if not any(found is not None and same_quantity(found, wanted) for found in stated):
            return "wrong"
    return "right"


@dataclass(frozen=True)
class Refusal:
    """A refused question that has a gold amount, and what its reason names."""

    names_amount: bool
    """An amount in the unit of a gold amount."""
    names_gold: bool


def refusals(items: Sequence[Item], cases: Sequence[BenchCase]) -> list[Refusal]:
    gold = {case.case_id: case for case in cases}
    found: list[Refusal] = []
    for item in items:
        for question in gold[item.case_id].questions:
            answer = item.outcomes[question.question_id].answer
            if not question.propositions or answer is None or answer.action != "refuse":
                continue
            wanted = [
                q
                for p in question.propositions
                if (q := parse_quantity(p.value, p.unit)) is not None
            ]
            units = {q.unit for q in wanted}
            named = [q for q in find_quantities(answer.reason) if q.unit in units]
            among = any(same_quantity(a, b) for a in named for b in wanted)
            found.append(Refusal(bool(named), among))
    return found


def still_in_force(cases: Sequence[BenchCase], store: Versions, today: date) -> frozenset[str]:
    """The gold versions that are the text of their article today."""
    current: set[str] = set()
    for case in cases:
        for question in case.questions:
            for proposition in question.propositions:
                version = store.in_force(proposition.cid, today)
                if version is not None and version.version_id == proposition.version_id:
                    current.add(proposition.version_id)
    return frozenset(current)


def measured(
    items: Sequence[Item], cases: Sequence[BenchCase], current: Collection[str]
) -> list[Measured]:
    """A row for each question of each stored item. `current` is `still_in_force`.

    A run may hold a part of the cases, but each of its cases whole.
    """
    gold = {case.case_id: case for case in cases}
    rows: list[Measured] = []
    for item in items:
        case = gold.get(item.case_id)
        if case is None:
            raise ValueError(f"no gold case {item.case_id}")
        if set(item.outcomes) != {q.question_id for q in case.questions}:
            raise ValueError(f"{item.case_id} does not hold the questions of its gold case")
        for question in case.questions:
            propositions = question.propositions
            later = max(propositions, key=lambda p: p.on) if propositions else None
            rows.append(
                Measured(
                    case_id=case.case_id,
                    question_id=question.question_id,
                    category=case.category,
                    measure=measure(item.outcomes[question.question_id].answer, propositions),
                    gold_in_force=None if later is None else later.version_id in current,
                )
            )
    return rows


def counts(rows: Sequence[Measured]) -> dict[Measure, int]:
    """Questions by measure; a measure that no question has is left out.

    The share of `right` is over `right`, `wrong` and `none`; that of `shown` over `shown` and
    `not_shown`.
    """
    return dict(Counter(row.measure for row in rows))


def by_category(rows: Sequence[Measured]) -> dict[Category, dict[Measure, int]]:
    return _grouped(rows, lambda row: row.category)


def by_validity(rows: Sequence[Measured]) -> dict[Validity, dict[Measure, int]]:
    """Where the gold version is still in force, today's text is the right text."""
    dated: dict[Validity, list[Measured]] = {}
    for row in rows:
        if row.validity is not None:
            dated.setdefault(row.validity, []).append(row)
    return {name: counts(group) for name, group in dated.items()}


def _grouped[K](
    rows: Sequence[Measured], key: Callable[[Measured], K]
) -> dict[K, dict[Measure, int]]:
    groups: dict[K, list[Measured]] = {}
    for row in rows:
        groups.setdefault(key(row), []).append(row)
    return {name: counts(group) for name, group in groups.items()}


def paired_table(
    first: Sequence[Measured], second: Sequence[Measured]
) -> dict[tuple[Measure, Measure], int]:
    """Questions by their measure in the first run and in the second."""
    return dict(Counter((a.measure, b.measure) for a, b in _pairs(first, second)))


def difference(
    first: Sequence[Measured],
    second: Sequence[Measured],
    of: Measure,
    *,
    seed: int,
    n: int = 10_000,
) -> Bootstrap:
    """The share of `of` in the first run less that in the second, resampling whole cases.

    Over the questions for which `of` can occur: with a gold amount for `right`, `wrong` and
    `none`, without one for `shown` and `not_shown`. `.interval(0.95)` is the two-sided bound.
    """
    with_gold = of in ("right", "wrong", "none")
    pairs = [(a, b) for a, b in _pairs(first, second) if (a.gold_in_force is not None) == with_gold]
    return cluster_bootstrap(
        [int(a.measure == of) - int(b.measure == of) for a, b in pairs],
        [a.case_id for a, _ in pairs],
        n=n,
        seed=seed,
    )


def _pairs(
    first: Sequence[Measured], second: Sequence[Measured]
) -> list[tuple[Measured, Measured]]:
    """In the order of the case and question ids, so that a seed gives the same resamples."""
    a = {(row.case_id, row.question_id): row for row in first}
    b = {(row.case_id, row.question_id): row for row in second}
    if a.keys() != b.keys() or (len(a), len(b)) != (len(first), len(second)):
        raise ValueError("the two runs do not hold the same questions, each once")
    return [(a[key], b[key]) for key in sorted(a)]
