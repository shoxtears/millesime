"""Reading fewer chunks with the cross-encoder: the policies, the retriever and the choice."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pytest
from test_retrieval_arms import FakeReranker, arm, corpus, empty_store

from millesime.retrieval import adaptive_eval
from millesime.retrieval.adaptive import (
    FULL,
    POLICIES,
    Policy,
    Retriever,
    arrange,
    read_scores,
)
from millesime.retrieval.adaptive_eval import (
    Row,
    Scored,
    choose,
    compare,
    orders,
    stamp,
    table,
)
from millesime.retrieval.evaluate import Query
from millesime.retrieval.rerank import CrossEncoderReranker

__all__ = ["corpus", "empty_store"]


@dataclass(frozen=True)
class Chunk:
    hash: bytes
    cid: str


def digest(index: int) -> bytes:
    return index.to_bytes(2)


FUSED = [digest(i) for i in range(40)]
CHUNKS = [Chunk(h, f"art{i}") for i, h in enumerate(FUSED)]


def reading(policy: Policy, scores: Sequence[float]) -> tuple[list[tuple[int, int]], int]:
    asked: list[tuple[int, int]] = []

    def score(start: int, end: int) -> Sequence[float]:
        asked.append((start, end))
        return scores[start:end]

    return asked, len(read_scores(policy, len(scores), score))


def named(name: str) -> Policy:
    return next(policy for policy in POLICIES if policy.name == name)


def test_the_policies_are_those_of_the_brief():
    assert [policy.name for policy in POLICIES] == [
        "fixed-0",
        "fixed-8",
        "fixed-16",
        "fixed-40",
        "adaptive-0.5",
        "adaptive-0.8",
        "adaptive-0.9",
        "adaptive-0.95",
        "adaptive-0.99",
    ]


@pytest.mark.parametrize(
    ("at", "score", "asked"),
    [
        (7, 0.9, [(0, 8)]),
        (7, 0.8999, [(0, 8), (8, 16), (16, 40)]),
        (8, 0.9, [(0, 8), (8, 16)]),
        (15, 0.9, [(0, 8), (8, 16)]),
        (15, 0.8999, [(0, 8), (8, 16), (16, 40)]),
        (16, 1.0, [(0, 8), (8, 16), (16, 40)]),
    ],
)
def test_adaptive_stops_at_the_first_batch_that_reaches_the_threshold(at, score, asked):
    scores = [score if i == at else 0.1 for i in range(40)]

    assert reading(named("adaptive-0.9"), scores) == (asked, asked[-1][1])


@pytest.mark.parametrize(("name", "count"), [("fixed-40", 5), ("adaptive-0.9", 5)])
def test_a_short_list_is_read_in_one_batch(name, count):
    assert reading(named(name), [0.1] * count) == ([(0, count)], count)


def test_depth_zero_reads_nothing_and_keeps_the_fused_order():
    assert reading(named("fixed-0"), [0.9] * 40) == ([], 0)
    assert arrange(FUSED, CHUNKS, []) == CHUNKS


def test_unread_chunks_follow_in_fused_order():
    found = arrange(FUSED, list(reversed(CHUNKS)), [0.1, 0.2, 0.3])

    assert found == [CHUNKS[2], CHUNKS[1], CHUNKS[0], *CHUNKS[3:]]


def test_an_article_is_placed_once_at_its_best_chunk():
    fused = FUSED[:4]
    found = [Chunk(fused[0], "a"), Chunk(fused[1], "b"), Chunk(fused[2], "a"), Chunk(fused[3], "c")]

    assert arrange(fused, found, [0.1, 0.5]) == [found[1], found[0], found[3]]
    # An unread chunk does not move an article the cross-encoder has placed.
    assert arrange(fused, found, [0.0]) == [found[0], found[1], found[3]]


def test_equal_scores_are_ordered_by_hash_then_article():
    fused = [digest(9), digest(1)]
    found = [Chunk(digest(9), "a"), Chunk(digest(1), "c"), Chunk(digest(1), "b")]

    assert arrange(fused, found, [0.5, 0.5]) == [found[2], found[1], found[0]]


class Counting(FakeReranker):
    def __init__(self) -> None:
        self.asked: list[int] = []

    def score(self, query, passages):
        self.asked.append(len(passages))
        return super().score(query, passages)


QUERIES = ["déduction des charges", "frais professionnels", "revenu fiscal de référence"]


@pytest.mark.db
@pytest.mark.parametrize("query", QUERIES)
def test_full_depth_gives_the_hits_of_hybrid_rerank(corpus, query):
    on = date(2005, 1, 1)
    lazy = Retriever(corpus.connection, corpus.embedder, FakeReranker(), FULL)

    assert lazy.search(query, on, 10) == arm(corpus, "hybrid+rerank").search(query, on, 10)


@pytest.mark.db
def test_the_retriever_scores_only_what_the_policy_reads(corpus):
    on = date(2005, 1, 1)
    full = arm(corpus, "hybrid+rerank").search("déduction des charges", on, 10)
    reranker = Counting()
    stops_early = Policy((2, 4, 40), 0.0)

    hits = Retriever(corpus.connection, corpus.embedder, reranker, stops_early).search(
        "déduction des charges", on, 10
    )

    assert reranker.asked == [2]
    assert {hit.cid for hit in hits} == {hit.cid for hit in full}
    assert [hit.score for hit in hits[2:]] == [0.0] * (len(hits) - 2)


@pytest.mark.db
def test_the_retriever_needs_a_date(corpus):
    with pytest.raises(ValueError, match="date"):
        Retriever(corpus.connection, corpus.embedder, FakeReranker(), FULL).search("x", None, 5)


def row(question: str, scores: dict[int, float], gold: int, on: int = 2005) -> Row:
    """40 chunks, one article each; chunk `gold` is the gold one."""
    return Row(
        question_id=question,
        on=date(on, 1, 1),
        cid=f"art{gold}",
        version_id=f"v{gold}",
        stamp={},
        commit="abc",
        chunks=[
            Scored(
                hash=digest(i).hex(),
                score=scores.get(i, 0.01),
                articles=[(f"art{i}", f"v{i}")],
            )
            for i in range(40)
        ],
    )


def test_the_table_counts_the_questions_that_lose_rank_1():
    # Both dates of q1 are at rank 1 at full depth; the second needs 16 chunks.
    rows = [row("q1", {0: 0.99}, 0), row("q1", {10: 0.97}, 10, 2010), row("q2", {3: 0.2}, 3)]

    figures = table(rows)

    assert figures["fixed-40"].rank1_kept == 2
    assert figures["fixed-8"].rank1_lost == 1
    assert figures["fixed-16"].rank1_lost == 0
    assert figures["fixed-8"].mean_read == 8
    assert figures["adaptive-0.9"].mean_read == pytest.approx((8 + 16 + 40) / 3)


def test_first_8_is_counted_against_full_depth():
    # Read, the gold chunk is first; unread, it is 21st.
    lost = compare([row("q1", {20: 0.9}, 20)], named("fixed-16"))

    assert (lost.first8_of, lost.first8_lost, lost.rank1_of, lost.rank1_lost) == (1, 1, 1, 1)


def test_the_choice_reads_the_fewest_chunks_among_those_that_keep_rank_1():
    rows = [row("q1", {0: 0.999}, 0), row("q2", {10: 0.97}, 10)]

    # fixed-16 and adaptive up to 0.95 keep both; the adaptive ones read 12 on average.
    assert choose(table(rows)) == named("adaptive-0.95")


def test_a_tie_goes_to_the_fixed_depth_then_to_the_higher_threshold():
    # adaptive-* and fixed-8 all read 8.
    assert choose(table([row("q1", {0: 0.999}, 0)])) == named("fixed-0")
    assert choose(table([row("q1", {1: 0.999}, 1)])) == named("fixed-8")
    # Every threshold reads 16, and so does fixed-16.
    assert choose(table([row("q1", {12: 0.999}, 12)])) == named("fixed-16")
    # Read 8 on the first row and 40 on the second: only adaptive beats fixed-40.
    rows = [row("q1", {1: 0.999}, 1), row("q2", {30: 0.999}, 30)]
    assert choose(table(rows)) == named("adaptive-0.99")


def test_when_only_full_depth_keeps_rank_1_it_is_chosen():
    assert choose(table([row("q1", {30: 0.3}, 30)])) == FULL


@pytest.mark.parametrize(("policies", "questions"), [(4, 60), (4, 7), (3, 60)])
def test_each_policy_stands_at_each_position_equally_often(policies, questions):
    names = [f"p{i}" for i in range(policies)]

    found = orders(names, questions, 0)

    assert len(found) == questions
    assert all(sorted(order) == names for order in found)
    for position in range(policies):
        counts = Counter(order[position] for order in found)
        assert max(counts[n] for n in names) - min(counts[n] for n in names) <= 1
    assert found == orders(names, questions, 0)


def scored(tmp_path: Path, monkeypatch, calibration: dict[str, str]) -> Path:
    """Scores of one question per split on disk, as `choose` finds them."""
    query = Query("q1", "?", date(2005, 1, 1), "art0", "v0", "s")
    monkeypatch.setattr(adaptive_eval, "_queries", lambda split: [query])
    monkeypatch.setattr(adaptive_eval, "_dataset_sha256", lambda split: split)
    monkeypatch.setattr(adaptive_eval, "_scores_path", lambda split: tmp_path / split)
    monkeypatch.setattr(adaptive_eval, "REPORT_PATH", tmp_path / "report.json")
    monkeypatch.setattr("sys.argv", ["adaptive_eval", "choose"])
    reranker = CrossEncoderReranker.key
    for split, changed in (("dev", {}), ("calibration", calibration)):
        digests = {"dataset_sha256": split, "reranker": reranker, "embedder": "e", "code": "c"}
        stored = row("q1", {0: 0.999}, 0).model_copy(update={"stamp": digests | changed})
        (tmp_path / split).write_text(stored.model_dump_json() + "\n")
    return tmp_path / "report.json"


def test_choose_takes_splits_that_differ_only_in_their_dataset(tmp_path, monkeypatch):
    report = scored(tmp_path, monkeypatch, {})

    adaptive_eval.main()

    assert '"scored_at"' in report.read_text()


def test_choose_refuses_splits_that_were_not_scored_alike(tmp_path, monkeypatch):
    report = scored(tmp_path, monkeypatch, {"code": "changed"})

    with pytest.raises(SystemExit, match="code"):
        adaptive_eval.main()

    assert not report.exists()


@pytest.mark.db
def test_the_stamp_changes_with_the_chunks_of_a_version(corpus):
    before = stamp(corpus.connection, "d", corpus.embedder.key)

    with corpus.connection.transaction(force_rollback=True):
        corpus.connection.execute("DELETE FROM chunk_version WHERE version_id = 'B1'")
        after = stamp(corpus.connection, "d", corpus.embedder.key)

    assert before["corpus"] != after["corpus"]
    assert before["code"] == after["code"]


@pytest.mark.db
@pytest.mark.parametrize("policy", POLICIES, ids=lambda policy: policy.name)
def test_the_retriever_is_named_after_its_policy(corpus, policy):
    lazy = Retriever(corpus.connection, corpus.embedder, FakeReranker(), policy)

    assert lazy.name == f"hybrid+rerank+{policy.name}"
    assert ("adaptive" in lazy.name) == (policy.threshold is not None)
