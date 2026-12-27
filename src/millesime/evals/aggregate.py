"""Rates over a set of scored cases, and recall of ranked lists, as PREREG section 3 defines.

Every rate keeps its numerator and denominator: a percentage alone hides how few cases it
rests on.
"""

from collections.abc import Callable, Mapping, Sequence
from datetime import date
from typing import get_args

from pydantic import BaseModel

from millesime.evals.cases import CaseScore
from millesime.evals.stats import upper_bound
from millesime.schema import BenchCase, Category, GoldQuestion

_ANSWERABLE: frozenset[Category] = frozenset({"explicit_twin", "implicit_date", "comparison"})


class Rate(BaseModel, frozen=True):
    numerator: int
    denominator: int

    @property
    def value(self) -> float | None:
        return self.numerator / self.denominator if self.denominator else None


class BoundedRate(Rate, frozen=True):
    """With the one-sided 95% Clopper-Pearson upper bound; None when nothing was counted."""

    upper_bound: float | None


class Metrics(BaseModel, frozen=True):
    grounded_accuracy: Rate
    coverage: Rate
    error_share: BoundedRate
    refusal_rate: Rate
    ask_rate: Rate
    over_refusal: Rate


class MetricsReport(BaseModel, frozen=True):
    """`by_category` holds the categories that have cases."""

    overall: Metrics
    by_category: dict[Category, Metrics]


class RankedVersion(BaseModel, frozen=True):
    cid: str
    version_id: str


class Recall(BaseModel, frozen=True):
    article: Rate
    version: Rate


class RecallReport(BaseModel, frozen=True):
    k: int
    overall: Recall
    by_category: dict[Category, Recall]


class QuestionRecall(BaseModel, frozen=True):
    """Whether one question's gold was among the first k: the unit recall is counted in.

    A comparison needs both of its dates: the article for `found_article`, each date's version
    for `found_version`.
    """

    question_id: str
    cid: str
    category: Category
    found_article: bool
    found_version: bool


Rankings = Mapping[tuple[str, date], Sequence[RankedVersion]]
"""Keyed by question id and gold date, best first; one article may appear several times."""


def aggregate(scores: Sequence[CaseScore], cases: Sequence[BenchCase]) -> MetricsReport:
    """Every case needs exactly one score: a case left out would flatter every rate."""
    scored = sorted(score.case_id for score in scores)
    expected = sorted(case.case_id for case in cases)
    if scored != expected:
        differing = sorted(set(scored) ^ set(expected)) or "duplicates"
        raise ValueError(f"scores and cases do not match: {differing}")
    categories: dict[str, Category] = {case.case_id: case.category for case in cases}
    return MetricsReport(
        overall=_metrics(scores, categories),
        by_category={
            category: _metrics(group, categories)
            for category in get_args(Category)
            if (group := [s for s in scores if categories[s.case_id] == category])
        },
    )


def question_recall(cases: Sequence[BenchCase], rankings: Rankings, k: int) -> list[QuestionRecall]:
    """One record per question that has gold propositions, in the order of the cases."""
    records: list[QuestionRecall] = []
    for case in cases:
        for question in case.questions:
            if not question.propositions:
                continue
            found_article, found_version = _found(question, rankings, k)
            records.append(
                QuestionRecall(
                    question_id=question.question_id,
                    # Both sides of a comparison are about one article.
                    cid=question.propositions[0].cid,
                    category=case.category,
                    found_article=found_article,
                    found_version=found_version,
                )
            )
    return records


def recall_at_k(cases: Sequence[BenchCase], rankings: Rankings, k: int) -> RecallReport:
    """The totals of `question_recall`."""
    records = question_recall(cases, rankings, k)
    return RecallReport(
        k=k,
        overall=_recall(records),
        by_category={
            category: _recall(group)
            for category in get_args(Category)
            if (group := [r for r in records if r.category == category])
        },
    )


def _metrics(scores: Sequence[CaseScore], categories: Mapping[str, Category]) -> Metrics:
    def among(member: Callable[[CaseScore], bool], counted: Callable[[CaseScore], bool]) -> Rate:
        population = [score for score in scores if member(score)]
        return Rate(numerator=sum(map(counted, population)), denominator=len(population))

    def answerable(score: CaseScore) -> bool:
        return categories[score.case_id] in _ANSWERABLE

    errors = among(lambda s: s.shown, lambda s: s.error)
    k, n = errors.numerator, errors.denominator
    return Metrics(
        grounded_accuracy=among(lambda s: True, lambda s: s.grounded),
        coverage=among(answerable, lambda s: s.shown),
        error_share=BoundedRate(
            numerator=k, denominator=n, upper_bound=upper_bound(k, n) if n else None
        ),
        # These cases have one question, so grounded means the system took the gold action.
        refusal_rate=among(lambda s: categories[s.case_id] == "refusal", lambda s: s.grounded),
        ask_rate=among(lambda s: categories[s.case_id] == "dateless", lambda s: s.grounded),
        over_refusal=among(answerable, lambda s: not s.shown),
    )


def _found(question: GoldQuestion, rankings: Rankings, k: int) -> tuple[bool, bool]:
    """Whether the gold articles, then the gold versions, are all among the first k."""
    articles, versions = True, True
    for proposition in question.propositions:
        first: dict[str, str] = {}
        for ranked in rankings[question.question_id, proposition.on]:
            first.setdefault(ranked.cid, ranked.version_id)
        top = dict(list(first.items())[:k])
        articles &= proposition.cid in top
        versions &= top.get(proposition.cid) == proposition.version_id
    return articles, versions


def _recall(records: Sequence[QuestionRecall]) -> Recall:
    total = len(records)
    return Recall(
        article=Rate(numerator=sum(r.found_article for r in records), denominator=total),
        version=Rate(numerator=sum(r.found_version for r in records), denominator=total),
    )
