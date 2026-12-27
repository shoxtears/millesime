import json
from datetime import date

import pytest
from training.build_data import build, lines
from training.nearcopy import share, shingles
from training_fakes import CLOSED, PROTOCOL, Worder, corpus, passage, words

from millesime.llm import LLM, RecordStore, SpendLedger


def ranked_everything(passages):
    """A search that returns every chunk, closed ones first: the builder has to filter."""
    ordered = sorted(passages, key=lambda p: (p.cid.startswith("T"), p.hash))
    return lambda question, on: [p.hash for p in ordered]


def run(tmp_path, passages, splits, *, live=True, pairs=40, limit=None):
    llm = LLM(
        mode="live" if live else "replay",
        ledger=SpendLedger(tmp_path / "spend.sqlite") if live else None,
        records=RecordStore(tmp_path / "records.sqlite", None),
        transport=Worder(),
    )
    return build(
        passages,
        splits,
        llm,
        ranked_everything(passages),
        commit=PROTOCOL,
        pairs=pairs,
        limit=limit,
    )


@pytest.fixture
def built(tmp_path):
    passages, splits = corpus()
    return run(tmp_path, passages, splits), passages, splits


def used(dataset):
    for pair in dataset.pairs:
        yield pair.cid, pair.positive
        yield from ((negative.cid, negative.text) for negative in pair.negatives)


def test_nothing_comes_from_an_article_of_a_closed_split(built):
    dataset, _, splits = built
    assert dataset.pairs
    assert {splits[cid] for cid, _ in used(dataset)} == {"train"}
    assert {splits[chunk.cid] for chunk in dataset.corpus} == {"train"}


@pytest.mark.parametrize("split", CLOSED)
def test_nothing_is_a_near_copy_of_a_closed_article(tmp_path, split):
    passages, splits = corpus()
    original = next(p for p in passages if p.cid == f"{split}0")
    splits["copy"] = "train"
    passages.append(passage("copy", original.body + " et encore ceci"))
    dataset = run(tmp_path, passages, splits, pairs=1000)
    assert "copy" not in {cid for cid, _ in used(dataset)}
    assert "copy" not in {chunk.cid for chunk in dataset.corpus}


def test_held_out_articles_share_nothing_with_the_training_part(built):
    dataset, _, _ = built
    held = [p for p in dataset.pairs if p.heldout]
    trained = [p for p in dataset.pairs if not p.heldout]
    assert held
    assert trained
    held_articles = {p.cid for p in held}
    training_articles = {p.cid for p in trained} | {n.cid for p in trained for n in p.negatives}
    assert not held_articles & training_articles
    for one in held:
        for other in trained:
            assert share(shingles(one.positive), shingles(other.positive)) < 0.6


def test_held_out_questions_can_be_answered_in_the_corpus_of_their_date(built):
    dataset, _, _ = built
    in_force = {chunk.hash for chunk in dataset.corpus}
    for pair in dataset.pairs:
        if pair.heldout:
            assert pair.hash in in_force
            assert pair.date == dataset.eval_date


def test_an_article_gives_at_most_two_chunks_from_different_versions(built):
    dataset, _, _ = built
    versions: dict[str, list[str]] = {}
    for pair in dataset.pairs:
        versions.setdefault(pair.cid, []).append(pair.version_id)
    assert max(map(len, versions.values())) == 2
    assert all(len(set(found)) == len(found) for found in versions.values())


def test_the_negatives_are_one_of_the_chapter_and_one_of_bm25(built):
    dataset, passages, _ = built
    chapter = {p.cid: p.section_path for p in passages}
    for pair in (p for p in dataset.pairs if not p.heldout):
        assert [n.kind for n in pair.negatives] == ["chapter", "bm25"]
        assert chapter[pair.negatives[0].cid] == chapter[pair.cid]
        assert len({pair.cid, *(n.cid for n in pair.negatives)}) == 3


def test_a_negative_that_repeats_the_positive_is_skipped(tmp_path):
    passages, splits = corpus()
    twins = [passage(f"same{n}", words("same"), chapter="Chapitre 9") for n in range(2)]
    splits |= {p.cid: "train" for p in twins}
    dataset = run(tmp_path, passages + twins, splits, pairs=1000)
    for pair in dataset.pairs:
        for negative in pair.negatives:
            assert share(shingles(pair.positive), shingles(negative.text)) < 0.6


def test_at_least_a_third_of_the_chunks_hold_no_amount(built):
    dataset, _, _ = built
    trained = [p for p in dataset.pairs if not p.heldout]
    assert sum("%" not in p.positive for p in trained) * 3 >= len(trained)


def test_the_four_styles_come_in_equal_shares(built):
    dataset, _, _ = built
    counts = [
        sum(p.style == style for p in dataset.pairs) for style in {p.style for p in dataset.pairs}
    ]
    assert len(counts) == 4
    assert max(counts) - min(counts) <= 1


def test_a_question_that_fails_a_check_is_dropped_and_counted(tmp_path, monkeypatch):
    def dated(self, request, *, timeout):
        reply = original(self, request, timeout=timeout)
        return reply.model_copy(update={"text": json.dumps({"question": "Quoi en 2001 ?"})})

    original = Worder.send
    monkeypatch.setattr(Worder, "send", dated)
    passages, splits = corpus()
    dataset = run(tmp_path, passages, splits)
    assert dataset.pairs == []
    assert dataset.dropped["date"] == dataset.requested


def test_the_same_recordings_give_the_same_files(tmp_path):
    passages, splits = corpus()
    first = run(tmp_path, passages, splits)
    again = run(tmp_path, list(reversed(passages)), splits, live=False)
    assert lines(first.pairs) == lines(again.pairs)
    assert lines(first.corpus) == lines(again.corpus)


def test_a_sample_is_the_beginning_of_the_full_run(tmp_path):
    passages, splits = corpus()
    sample = run(tmp_path, passages, splits, limit=8)
    full = run(tmp_path, passages, splits)
    assert [p.question for p in sample.pairs] == [p.question for p in full.pairs[:8]]


def test_the_date_of_a_training_question_is_one_of_its_version(built):
    dataset, passages, _ = built
    version = {p.hash: p for p in passages}
    for pair in dataset.pairs:
        source = version[pair.hash]
        assert source.valid_from <= pair.date
        assert source.valid_to is None or pair.date < source.valid_to
        assert pair.date <= date(2026, 8, 5)
