"""H1, H3 and the pairwise comparisons, from the listed retrieval runs."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import pairwise

from pydantic import JsonValue

from millesime.evals.aggregate import QuestionRecall, RankedVersion, question_recall
from millesime.evals.binomial import p_value
from millesime.evals.decisions import H3Result, h3_cutoff, tuning_helps
from millesime.evals.stats import holm
from millesime.quantities import Unit
from millesime.report.figure import Figure, clustered, rounded, seed
from millesime.report.roles import (
    CHOICES_PATH,
    TUNED,
    Choices,
    RetrievalItem,
    RetrievalSet,
    RoleError,
    Roles,
)
from millesime.retrieval.arms import ARMS
from millesime.schema import BenchCase, GoldProposition, GoldQuestion

_CUTS = (1, 5)
_NAMED = {"names the article": "named", "does not": "never_named"}

Items = Mapping[RetrievalSet, Mapping[str, list[RetrievalItem]]]


@dataclass
class Retrieval:
    figures: dict[str, Figure] = field(default_factory=dict[str, Figure])
    h3: dict[str, JsonValue] | None = None


def found_at(items: list[RetrievalItem], k: int) -> list[QuestionRecall]:
    """Per question, through the same function that the decision on k and H3 rest on."""
    by_question: dict[str, list[RetrievalItem]] = {}
    for item in items:
        by_question.setdefault(item.question_id, []).append(item)
    rankings = {
        (item.question_id, item.on): [
            RankedVersion(cid=cid, version_id=version) for cid, version in item.ranked
        ]
        for item in items
    }
    return question_recall([_case(q, of) for q, of in by_question.items()], rankings, k)


def retrieval_report(
    items: Items, roles: Roles, protocol_commit: str, choices: Choices | None
) -> Retrieval:
    report = Retrieval()
    _recall(report, items, roles, protocol_commit)
    k = _cutoff(report, items, roles)
    if k is not None:
        if choices is not None and choices.h3_k != k:
            raise RoleError(f"{CHOICES_PATH} records k = {choices.h3_k}; the dev run gives {k}")
        _h3(report, items, roles, k, choices, protocol_commit)
        _pairwise(report, items, roles, k)
    return report


def _recall(report: Retrieval, items: Items, roles: Roles, commit: str) -> None:
    """H1. A masked question is filed like the original question of the same id."""
    named = {
        item.question_id: _NAMED.get(item.stratum, item.stratum)
        for of in items.get("fiscalqa_original", {}).values()
        for item in of
    }
    for name, arms in items.items():
        for role, of in arms.items():
            runs = (roles.retrieval[name][role],)
            strata = {
                item.question_id: named.get(item.question_id, item.stratum)
                if name.startswith("fiscalqa")
                else item.stratum
                for item in of
            }
            for k in _CUTS:
                records = found_at(of, k)
                for stratum in ["all", *sorted(set(strata.values()))]:
                    kept = [
                        r for r in records if stratum == "all" or strata[r.question_id] == stratum
                    ]
                    articles = [r.cid for r in kept]
                    for kind, found in (
                        ("article", [r.found_article for r in kept]),
                        ("version", [r.found_version for r in kept]),
                    ):
                        key = f"recall.{name}.{role}.{stratum}.{kind}@{k}"
                        report.figures[key] = clustered(found, articles, seed(commit, key), runs)


def _cutoff(report: Retrieval, items: Items, roles: Roles) -> int | None:
    base = items.get("dev", {}).get("dense")
    if base is None:
        return None
    records = found_at(base, 5)
    cutoff = h3_cutoff([r.cid for r in records], [r.found_article for r in records])
    report.figures["h3.k"] = Figure(
        value=cutoff.k,
        n=cutoff.articles,
        method=f"rule of PREREG section 5 on dev recall@5 {cutoff.recall_at_5:.3f}",
        runs=(roles.retrieval["dev"]["dense"],),
    )
    return cutoff.k


def _h3(
    report: Retrieval,
    items: Items,
    roles: Roles,
    k: int,
    choices: Choices | None,
    commit: str,
) -> None:
    """The primary comparison decides. The others are figures without a verdict."""

    def compare(
        name: RetrievalSet, base: str, tuned: str, keep: Callable[[QuestionRecall], bool], at: str
    ) -> tuple[H3Result, tuple[str, ...]] | None:
        of = items.get(name, {})
        if base not in of or tuned not in of:
            return None
        before = {r.question_id: r for r in found_at(of[base], k) if keep(r)}
        after = {r.question_id: r for r in found_at(of[tuned], k) if keep(r)}
        if not before:
            return None
        questions = sorted(before)
        result = tuning_helps(
            [before[q].cid for q in questions],
            [after[q].found_article for q in questions],
            [before[q].found_article for q in questions],
            k=k,
            seed=seed(commit, at),
        )
        return result, (roles.retrieval[name][base], roles.retrieval[name][tuned])

    def every(record: QuestionRecall) -> bool:
        return True

    def comparison(record: QuestionRecall) -> bool:
        return record.category == "comparison"

    def single(record: QuestionRecall) -> bool:
        return record.category != "comparison"

    primary = compare("test", "dense", "dense+tuned", every, "h3")
    if primary is not None:
        result, runs = primary
        arm = None if choices is None else choices.shipped_arm
        report.h3 = {
            **_rounded(result),
            "runs": list(runs),
            "shipped_arm": arm,
            "ships": _ships(items, k, arm, result),
        }
    secondaries = {
        "hybrid": compare("test", "hybrid", "hybrid+tuned", every, "h3.hybrid"),
        "hybrid+rerank": compare(
            "test", "hybrid+rerank", "hybrid+rerank+tuned", every, "h3.hybrid+rerank"
        ),
        "fiscalqa_masked": compare(
            "fiscalqa_masked", "dense", "dense+tuned", every, "h3.fiscalqa_masked"
        ),
        "single_date": _by_category(compare, items, single, "h3.single_date"),
        "comparison": _by_category(compare, items, comparison, "h3.comparison"),
    }
    for label, found in secondaries.items():
        if found is not None:
            result, runs = found
            report.figures[f"h3.secondary.{label}"] = Figure(
                value=rounded(result.difference),
                n=result.articles,
                interval=(rounded(result.lower), rounded(result.upper)),
                method=f"recall@{k} tuned minus base; one-sided 95% bounds, bootstrap on articles",
                runs=runs,
            )


def _by_category(
    compare: Callable[..., tuple[H3Result, tuple[str, ...]] | None],
    items: Items,
    keep: Callable[[QuestionRecall], bool],
    at: str,
) -> tuple[H3Result, tuple[str, ...]] | None:
    # Retrieval items file a dev or test question under its category.
    category = {i.question_id: i.stratum for i in items.get("test", {}).get("dense", [])}

    def kept(record: QuestionRecall) -> bool:
        return keep(
            QuestionRecall(
                question_id=record.question_id,
                cid=record.cid,
                category="comparison"
                if category.get(record.question_id) == "comparison"
                else "implicit_date",
                found_article=record.found_article,
                found_version=record.found_version,
            )
        )

    return compare("test", "dense", "dense+tuned", kept, at)


def _ships(items: Items, k: int, arm: str | None, result: H3Result) -> bool | None:
    """PREREG section 5: supported, and the shipped arm finds no fewer articles with it."""
    if result.verdict != "supported":
        return False
    of = items.get("test", {})
    if arm is None or arm not in of or arm + TUNED not in of:
        return None
    return _article_recall(of[arm + TUNED], k) >= _article_recall(of[arm], k)


def _article_recall(items: list[RetrievalItem], k: int) -> Fraction:
    """As in H3: each article's questions averaged first, every article with equal weight.

    Exact, so that a tie is a tie.
    """
    found: dict[str, list[bool]] = {}
    for record in found_at(items, k):
        found.setdefault(record.cid, []).append(record.found_article)
    return sum((Fraction(sum(of), len(of)) for of in found.values()), Fraction()) / len(found)


def _pairwise(report: Retrieval, items: Items, roles: Roles, k: int) -> None:
    """Neighbouring arms on the test split, one family with Holm's correction."""
    of = items.get("test", {})
    family: dict[str, tuple[float, int, tuple[str, ...]]] = {}
    differences: dict[str, float] = {}
    for first, second in pairwise(ARMS):
        if first not in of or second not in of:
            continue
        a = {r.question_id: r for r in found_at(of[first], k)}
        b = {r.question_id: r for r in found_at(of[second], k)}
        by_article: dict[str, int] = {}
        for question, record in a.items():
            change = int(b[question].found_article) - int(record.found_article)
            by_article[record.cid] = by_article.get(record.cid, 0) + change
        better = sum(v > 0 for v in by_article.values())
        worse = sum(v < 0 for v in by_article.values())
        p = p_value(better, better + worse) if better + worse else 1.0
        name = f"{first} to {second}"
        family[name] = (
            p,
            len(by_article),
            (roles.retrieval["test"][first], roles.retrieval["test"][second]),
        )
        differences[name] = (
            sum(r.found_article for r in b.values()) - sum(r.found_article for r in a.values())
        ) / len(a)
    # Holm's correction is over the whole family of the protocol; part of it has none.
    complete = len(family) == len(ARMS) - 1
    adjusted = holm({name: p for name, (p, _, _) in family.items()})
    for name, (_, n, runs) in family.items():
        correction = (
            f"Holm-adjusted p = {adjusted[name]:.4f}"
            if complete
            else "no adjusted p until every pair of the family has run"
        )
        report.figures[f"pairwise.{name}"] = Figure(
            value=rounded(differences[name]),
            n=n,
            method=f"change in article recall@{k}; two-sided exact sign test over articles, "
            f"{correction}",
            runs=runs,
        )


def _case(question_id: str, items: list[RetrievalItem]) -> BenchCase:
    """Only ids and dates matter to recall; the category is read from `stratum` elsewhere."""
    return BenchCase(
        case_id=question_id,
        category="implicit_date",
        cid=None,
        questions=(
            GoldQuestion(
                question_id=question_id,
                prompt="",
                action="answer",
                propositions=tuple(
                    GoldProposition(
                        on=item.on,
                        cid=item.gold[0],
                        version_id=item.gold[1],
                        subject="",
                        condition="",
                        value="",
                        unit=Unit.EUR,
                        span="",
                        span_start=0,
                        span_end=0,
                    )
                    for item in items
                ),
            ),
        ),
        notes={},
    )


def _rounded(result: H3Result) -> dict[str, JsonValue]:
    dumped = result.model_dump(mode="json")
    return {k: rounded(v) if isinstance(v, float) else v for k, v in dumped.items()}
