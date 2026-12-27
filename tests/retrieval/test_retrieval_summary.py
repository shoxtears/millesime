"""Figures of the dev report and the three choices, from run records on disk."""

from datetime import date
from pathlib import Path

import pytest
from pydantic import JsonValue

from millesime.evals.aggregate import RankedVersion
from millesime.quantities import Unit
from millesime.retrieval import evaluate
from millesime.retrieval.evaluate import Query, dev_queries, rank, searched_dates
from millesime.retrieval.hits import DateRange, Hit
from millesime.retrieval.summary import choices, latest_runs, summarise
from millesime.schema import BenchCase, GoldProposition, GoldQuestion

EARLY, LATE = date(2005, 1, 1), date(2015, 1, 1)


def proposition(on: date, version_id: str, cid: str = "A") -> GoldProposition:
    return GoldProposition(
        on=on,
        cid=cid,
        version_id=version_id,
        subject="",
        condition="",
        value="1",
        unit=Unit.PERCENT,
        span="1",
        span_start=0,
        span_end=1,
    )


def question(question_id: str, *propositions: GoldProposition) -> GoldQuestion:
    return GoldQuestion(
        question_id=question_id, prompt=question_id, action="answer", propositions=propositions
    )


COMPARISON = BenchCase(
    case_id="c",
    category="comparison",
    cid="A",
    questions=(question("c-1", proposition(LATE, "A2"), proposition(EARLY, "A1")),),
    notes={"change_kind": "amount"},
)


def test_the_sides_of_a_comparison_are_told_apart_by_date():
    queries = dev_queries([COMPARISON])

    assert [(q.on, q.side, q.change_kind) for q in queries] == [
        (LATE, "later", "amount"),
        (EARLY, "earlier", "amount"),
    ]


@pytest.mark.parametrize(
    ("read", "expected"),
    [
        ((), [None, None]),
        ((LATE, EARLY), [LATE, EARLY]),
        # One date for two sides: both are searched on it, as the user would get.
        ((LATE,), [LATE, LATE]),
        # Two wrong dates for two sides: paired in time order.
        ((date(2016, 1, 1), date(2006, 1, 1)), [date(2016, 1, 1), date(2006, 1, 1)]),
    ],
)
def test_the_resolved_dates_are_given_to_the_sides(read, expected):
    queries = dev_queries([COMPARISON])

    found = searched_dates(queries, {"c-1": read})

    assert [found[q.question_id, q.on] for q in queries] == expected


class Dated:
    name = "dated"
    requires_date = True

    def search(self, query, as_of, k):
        version = "A1" if as_of == EARLY else "A2"
        return [Hit("A", version, "1", "c", b"h", "t", 1.0, DateRange(EARLY, None))]


def test_without_a_date_a_dated_arm_finds_nothing():
    queries = dev_queries([COMPARISON])
    searched = searched_dates(queries, {"c-1": ()})

    assert rank(Dated(), queries, searched) == {("c-1", EARLY): [], ("c-1", LATE): []}


def record(
    root: Path,
    split: str,
    arm: str,
    models: tuple[str, ...],
    queries: list[Query],
    found: int,
) -> str:
    """The first `found` questions get their gold article first."""
    rankings = {
        (q.question_id, q.on): [
            RankedVersion(cid=q.cid, version_id=q.version_id)
            if index < found
            else RankedVersion(cid="other", version_id="other")
        ]
        for index, q in enumerate(queries)
    }
    source = root / f"{split}.jsonl"
    source.write_text("x")
    return evaluate._record(
        evaluate._Dataset(split, queries, source),
        arm,
        models,
        "",
        rankings,
        {"p50": 1.0, "p95": 2.0},
        root=root,
        state=evaluate.RepositoryState("abc", False),
    )


def fifty() -> list[Query]:
    return [
        Query(f"q{i}", "?", EARLY, f"A{i}", "V", "implicit_date", change_kind="amount")
        for i in range(50)
    ]


BGE, QWEN = "BAAI/bge-m3@1", "Qwen/Qwen3-Embedding-0.6B@2"


@pytest.mark.parametrize(
    ("qwen_found", "embedder"),
    # One more question of 50 is exactly 2 points; less than that stays with bge-m3.
    [(40, BGE), (41, QWEN)],
)
def test_the_base_embedder_needs_two_points_to_leave_bge(tmp_path, qwen_found, embedder):
    for arm, model, found in [
        ("dense", BGE, 40),
        ("dense", QWEN, qwen_found),
        ("hybrid+rerank", BGE, 45),
        ("hybrid+rerank", QWEN, 45),
        ("bm25", None, 45),
    ]:
        record(tmp_path, "dev", arm, (model,) if model else (), fifty(), found)

    chosen = choices(latest_runs(tmp_path))

    assert chosen["base_embedder"] == embedder
    assert chosen["shipped_arm"] == "hybrid+rerank"
    assert chosen["h3_k"] == 5


def test_another_arm_ships_only_when_strictly_better(tmp_path):
    for arm, found in [("dense", 48), ("hybrid+rerank", 45), ("bm25", 46)]:
        record(tmp_path, "dev", arm, () if arm == "bm25" else (BGE,), fifty(), found)

    chosen = choices(latest_runs(tmp_path))

    assert (chosen["shipped_arm"], chosen["h3_k"]) == ("dense", 1)


def counted(report: dict[str, dict[str, JsonValue]], section: str, *keys: str) -> JsonValue:
    value: JsonValue = report[section]
    for key in keys:
        assert isinstance(value, dict)
        value = value[key]
    return value


def test_the_report_has_every_breakdown_and_the_cost_of_date_errors(tmp_path):
    queries = dev_queries([COMPARISON])
    for split, found in [("dev", 2), ("dev_resolved", 1)]:
        record(tmp_path, split, "bm25", (), queries, found)

    report = summarise(latest_runs(tmp_path))

    entry = "dev: bm25"
    one = {"found": 1, "of": 1}
    assert counted(report, entry, "recall", "all", "article@5") == one
    assert counted(report, entry, "by_change_kind", "amount", "version@5") == one
    assert counted(report, entry, "by_side", "comparison later", "article@1") == one
    assert counted(report, entry, "latency_s") == {"p50": 1.0, "p95": 2.0}
    cost = "cost of date errors (gold minus resolved, questions found)"
    lost = {"article@1": 1, "article@5": 1, "version@1": 1, "version@5": 1}
    assert counted(report, cost, "bm25") == lost
