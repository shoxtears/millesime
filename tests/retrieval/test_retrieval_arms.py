"""Retrieval arms over a small corpus of its own: fake vectors, gaps between versions, one
number in three codes."""

import hashlib
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import cast

import numpy as np
import psycopg
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from psycopg.rows import TupleRow

from millesime.agent.trace import Trace
from millesime.data.corpus import RawVersion
from millesime.evals.confirmatory import RetrievalConfiguration
from millesime.index.chunker import chunk_article
from millesime.index.embed import embed_missing
from millesime.index.spec import BGE_M3, EmbedderSpec
from millesime.index.tables import replace_chunks, winning_versions
from millesime.llm import LLM
from millesime.retrieval import DATED_ARMS, Hit, build, cache
from millesime.retrieval.cache import cached
from millesime.retrieval.candidates import MissingVectors
from millesime.retrieval.evaluate import configurations, open_datasets
from millesime.store.ingest import ingest
from millesime.store.migrate import migrate

pytestmark = pytest.mark.db

SCHEMA = "retrieval_test"
CGI = "LEGITEXT000006069577"
LPF = "LEGITEXT000006069583"
ANNEXE_II = "LEGITEXT000006069569"
ANNEXE_III = "LEGITEXT000006069574"
TODAY = date(2026, 8, 5)


class FakeEmbedder:
    """A unit vector of its own for every text, the same each time."""

    key = "test/fake@00000000"

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        return np.stack([self.encode_query(text) for text in texts])

    def encode_query(self, text: str) -> np.ndarray:
        seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8])
        vector = np.random.default_rng(seed).standard_normal(1024).astype(np.float32)
        return vector / np.linalg.norm(vector)


def version(
    version_id: str,
    cid: str,
    num: str,
    markup: str,
    start: int,
    end: int,
    code_id: str = CGI,
) -> RawVersion:
    return RawVersion(
        version_id=version_id,
        cid=cid,
        num=num,
        status="VIGUEUR",
        html=markup,
        text="",
        nota="",
        start=date(start, 1, 1),
        end=date(end, 1, 1),
        version_no=Decimal(start),
        code_id=code_id,
        section_path="Titre > Chapitre",
    )


def paragraph(words: str, times: int = 1) -> str:
    return "<p>" + " ".join([words] * times) + "</p>"


VERSIONS = [
    # Changes twice, and applies to nothing between 2010 and 2012.
    version("A1", "A", "39", paragraph("La déduction des charges est de 10 francs."), 1980, 2000),
    version("A2", "A", "39", paragraph("La déduction des charges est de 20 francs."), 2000, 2010),
    version("A3", "A", "39", paragraph("La déduction des charges est de 30 euros."), 2012, 2999),
    version("B1", "B", "302 bis ZI", paragraph("Le prélèvement sur les jeux."), 1990, 2999),
    version("C1", "C", "1417", paragraph("Le revenu fiscal de référence."), 1995, 2999),
    version("D1", "D", "168", paragraph("Le train de vie du contribuable."), 1980, 2999),
    version("E1", "E", "168", paragraph("La vérification."), 1980, 2999, ANNEXE_II),
    version("F1", "F", "168", paragraph("Le paiement."), 1980, 2999, ANNEXE_III),
    version("G1", "G", "L. 16 B", paragraph("La visite domiciliaire."), 1990, 2999, LPF),
    # Long enough to be cut in several chunks.
    version(
        "H1",
        "H",
        "83",
        "".join(f"<p>{n}° " + "frais professionnels " * 200 + "</p>" for n in (1, 2, 3)),
        1985,
        2999,
    ),
]


@dataclass(frozen=True)
class Corpus:
    connection: psycopg.Connection[TupleRow]
    embedder: FakeEmbedder


def fill(connection: psycopg.Connection[TupleRow], versions: Sequence[RawVersion]) -> Corpus:
    ingest(connection, versions)
    chunked = {
        stored.version_id: chunk_article(stored, lambda text: len(text.split()))
        for stored in winning_versions(connection)
    }
    replace_chunks(connection, chunked)
    embedder = FakeEmbedder()
    embed_missing(connection, embedder)
    return Corpus(connection, embedder)


@pytest.fixture(scope="module")
def empty_store(test_database):
    with psycopg.connect(test_database) as connection:
        connection.execute(f"CREATE SCHEMA {SCHEMA}")
        connection.execute(f"SET LOCAL search_path TO {SCHEMA}, public")
        migrate(connection)
        yield connection
        connection.rollback()


@pytest.fixture(scope="module")
def corpus(empty_store):
    return fill(empty_store, VERSIONS)


class FakeReranker:
    """Prefers the passage that shares most words with the query."""

    key = "test/shared-words"

    def score(self, query, passages):
        words = set(query.lower().split())
        return [len(words & set(p.lower().split())) / (len(words) + 1) for p in passages]


def arm(corpus, name):
    return build(
        name, corpus.connection, embedder=corpus.embedder, reranker=FakeReranker(), today=TODAY
    )


def in_force(connection, on: date) -> set[str]:
    rows = connection.execute(
        "SELECT version_id FROM version_interval WHERE valid @> %s::date", [on]
    ).fetchall()
    return {row[0] for row in rows}


QUERIES = st.sampled_from(
    [
        "déduction des charges",
        "frais professionnels",
        "D'après le texte en vigueur au 3 mai 1996, l'article 39 du CGI ?",
        "revenu fiscal de référence",
        "zzz aucun mot connu",
        "",
    ]
)


@settings(max_examples=40, deadline=None)
@given(query=QUERIES, on=st.dates(date(1970, 1, 1), date(2030, 1, 1)))
def test_no_hit_outside_as_of(corpus, query, on):
    applicable = in_force(corpus.connection, on)
    for name in DATED_ARMS:
        hits = arm(corpus, name).search(query, on, 10)
        assert {hit.version_id for hit in hits} <= applicable
        assert all(on in hit.valid for hit in hits)


@pytest.mark.parametrize("name", DATED_ARMS)
def test_dated_arms_require_a_date(corpus, name):
    with pytest.raises(ValueError, match="date"):
        arm(corpus, name).search("déduction", None, 5)


@pytest.mark.parametrize("name", ["dense", "hybrid", "hybrid+rerank"])
def test_each_article_is_ranked_once_with_its_best_chunk(corpus, name):
    hits = arm(corpus, name).search("frais professionnels", date(2005, 1, 1), 10)

    assert len([hit.cid for hit in hits]) == len({hit.cid for hit in hits})
    assert [hit.score for hit in hits] == sorted((hit.score for hit in hits), reverse=True)
    long = next(hit for hit in hits if hit.cid == "H")
    assert "frais professionnels" in long.text
    assert "CGI" not in long.text  # the body, without the prefix the index adds


def test_bm25_ranks_the_article_that_holds_the_words(corpus):
    hits = arm(corpus, "bm25").search("déduction des charges", date(2005, 1, 1), 5)

    assert [(hit.cid, hit.version_id) for hit in hits[:1]] == [("A", "A2")]
    assert (hits[0].num, hits[0].valid.start, hits[0].valid.end) == (
        "39",
        date(2000, 1, 1),
        date(2010, 1, 1),
    )


@pytest.mark.parametrize("name", ["bm25", "hybrid"])
def test_versions_out_of_date_do_not_crowd_out_the_one_in_force(empty_store, name):
    # More old matches than the candidate cut: filtering after it would leave nothing.
    old = [
        version(f"OLD{i}", f"OLD{i}", f"{700 + i}", paragraph("vignette " * 5), 1980, 1990)
        for i in range(60)
    ]
    new = version("NEW", "NEW", "900", paragraph("vignette et autres droits divers"), 2000, 2999)
    with empty_store.transaction(force_rollback=True):
        filled = fill(empty_store, [*old, new])

        hits = arm(filled, name).search("vignette", date(2005, 1, 1), 5)

    assert [hit.cid for hit in hits] == ["NEW"]


def test_dense_equals_brute_force(corpus):
    on = date(2005, 1, 1)
    rows = corpus.connection.execute(
        "SELECT i.cid, e.embedding::real[] FROM version_interval i "
        "JOIN chunk_version cv USING (version_id) JOIN chunk_embedding e USING (hash) "
        "WHERE i.valid @> %s::date",
        [on],
    ).fetchall()
    for query in ("un", "deux", "trois"):
        wanted = corpus.embedder.encode_query(query)
        best: dict[str, float] = {}
        for cid, stored in rows:
            vector = np.asarray(stored, dtype=np.float32)
            similarity = float(vector @ wanted / np.linalg.norm(vector))
            best[cid] = max(similarity, best.get(cid, -2.0))
        expected = sorted(best, key=lambda cid: -best[cid])

        hits = arm(corpus, "dense").search(query, on, 20)

        assert [hit.cid for hit in hits] == expected
        assert [hit.score for hit in hits] == pytest.approx(
            [best[cid] for cid in expected], abs=1e-3
        )


def test_static_arm_ignores_date(corpus):
    static = arm(corpus, "static-dense")

    results = [static.search("déduction", on, 10) for on in (None, date(1985, 1, 1))]

    assert results[0] == results[1]
    assert not static.requires_date
    assert {hit.version_id for hit in results[0]} <= in_force(corpus.connection, TODAY)


def found(hits: list[Hit]) -> list[str]:
    return [hit.version_id for hit in hits]


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        ("Au 3 mai 1996, que dit l'article 39 du CGI ?", "A1"),
        # The date of the text asked for, among the dates the question also mentions.
        ("Texte en vigueur au 3 mai 1996 : un prêt conclu le 1er juin 2003, article 39 ?", "A1"),
        ("Au 1er janvier 2000, que dit l'article 39 ?", "A2"),
        ("Au 7 mai 2022, l'art. 302 bis ZI du CGI prévoit quoi ?", "B1"),
        ("Le 2014-05-30, que permet l'article 1417 I du CGI ?", "C1"),
        ("Au 3 juin 2003, que dit l'article L16 B du livre des procédures fiscales ?", "G1"),
        ("Au 3 juin 2003, que dit l'article 168 du CGI ?", "D1"),
        ("Au 3 juin 2003, que dit l'article 168 de l'annexe III au CGI ?", "F1"),
        ("Au 3 juin 2003, l'article L. 441-3 CCH (art. 302 bis ZI du CGI) ?", "B1"),
        ("Au 3 juin 2003, au sens de l'article 1417, que vaut (art. 1417 I du CGI) ?", "C1"),
    ],
)
def test_regex_lookup_reads_prompt_only(corpus, prompt, expected):
    lookup = arm(corpus, "regex-lookup")

    assert found(lookup.search(prompt, None, 5)) == [expected]
    # The date given by the caller changes nothing.
    assert found(lookup.search(prompt, date(2015, 1, 1), 5)) == [expected]


@pytest.mark.parametrize(
    "prompt",
    [
        "Au 3 juin 2003, que dit l'article 168 ?",  # three codes
        "Au 3 juin 2003, que disent les articles 39 et 302 bis ZI du CGI ?",
        "Au 3 juin 2003, l'article 39 renvoie-t-il à l'article 1417 du CGI ?",
        "Que dit l'article 39 du CGI ?",  # no date
        "Au 3 juin 2003, quelle est la déduction ?",  # no article
        "Au 3 juin 2011, que dit l'article 39 du CGI ?",  # not in force then
        "Au 3 juin 2003, que dit l'article 4000 du CGI ?",
        "Entre le 3 juin 2003 et le 3 juin 2013, comment l'article 39 a-t-il changé ?",
    ],
)
def test_ambiguous_lookup_is_a_miss(corpus, prompt):
    assert arm(corpus, "regex-lookup").search(prompt, date(2003, 6, 3), 5) == []


def test_the_reranker_orders_the_fused_candidates(corpus):
    class Contrary:
        key = "test/contrary"

        def score(self, query, passages):
            return [1.0 if "jeux" in passage else 0.1 for passage in passages]

    reranked = build(
        "hybrid+rerank", corpus.connection, embedder=corpus.embedder, reranker=Contrary()
    )

    hits = reranked.search("déduction des charges", date(2005, 1, 1), 3)

    assert (hits[0].cid, hits[0].score) == ("B", 1.0)


def test_unknown_arm_and_missing_model_are_rejected(corpus):
    with pytest.raises(ValueError, match="unknown"):
        build("splade", corpus.connection)
    with pytest.raises(ValueError, match="embedder"):
        build("dense", corpus.connection)


def test_the_tuned_arm_is_the_reranking_arm_under_its_own_name(corpus):
    tuned = arm(corpus, "hybrid+rerank+tuned")

    assert tuned.name == "hybrid+rerank+tuned"
    assert tuned.search("déduction", date(2005, 1, 1), 3) == arm(corpus, "hybrid+rerank").search(
        "déduction", date(2005, 1, 1), 3
    )


class NoModel:
    def call(self, request):
        raise AssertionError("retrieval calls no model")


class Slow(FakeReranker):
    """Takes long enough to tell a computed result from a stored one, and counts its work."""

    def __init__(self) -> None:
        self.calls = 0

    def score(self, query, passages):
        self.calls += 1
        time.sleep(0.2)
        return super().score(query, passages)


def stored(corpus, tmp_path, reranker, name="hybrid+rerank", embedder=None, **options):
    return cached(
        name,
        corpus.connection,
        path=tmp_path / "cache.sqlite",
        embedder=embedder or corpus.embedder,
        reranker=reranker,
        today=TODAY,
        **options,
    )


ON = date(2005, 1, 1)


def test_a_stored_result_is_the_same_and_keeps_the_time_it_first_took(corpus, tmp_path):
    reranker = Slow()
    first, taken = stored(corpus, tmp_path, reranker).timed("frais professionnels", ON, 5)

    again, reported = stored(corpus, tmp_path, reranker).timed("frais professionnels", ON, 5)

    assert again == first
    assert again == arm(corpus, "hybrid+rerank").search("frais professionnels", ON, 5)
    assert reranker.calls == 1
    assert taken >= 0.2
    assert reported == taken


def test_a_run_record_counts_the_first_time_not_the_cache_hit(corpus, tmp_path):
    retriever = stored(corpus, tmp_path, Slow())
    retriever.search("jeux", ON, 5)
    trace = Trace(cast("LLM", NoModel()))

    started = time.monotonic()
    with trace.step("search"):
        retriever.search("jeux", ON, 5)

    assert time.monotonic() - started < 0.2
    assert trace.steps[0].latency_ms >= 200


def test_refreshing_measures_again(corpus, tmp_path):
    reranker = Slow()
    stored(corpus, tmp_path, reranker).search("jeux", ON, 5)

    stored(corpus, tmp_path, reranker, refresh=True).search("jeux", ON, 5)

    assert reranker.calls == 2


def test_a_changed_component_never_returns_an_old_result(corpus, tmp_path):
    reranker = Slow()
    stored(corpus, tmp_path, reranker).search("jeux", ON, 5)

    stored(corpus, tmp_path, reranker).search("jeux", ON, 4)
    stored(corpus, tmp_path, reranker).search("jeux", date(2006, 1, 1), 5)

    other = Slow()
    other.key = "test/another-revision"
    stored(corpus, tmp_path, other).search("jeux", ON, 5)

    with corpus.connection.transaction(force_rollback=True):
        corpus.connection.execute("DELETE FROM chunk_version WHERE version_id = 'D1'")
        hits = stored(corpus, tmp_path, reranker).search("jeux", ON, 20)
        assert "D1" not in {
            hit.version_id for hit in stored(corpus, tmp_path, reranker).search("jeux", ON, 5)
        }

    assert hits
    assert (reranker.calls, other.calls) == (5, 1)


def test_the_stored_arms_behave_like_the_arms(corpus, tmp_path):
    for name in ("regex-lookup", "static-dense", "bm25"):
        query = "Au 3 mai 1996, que dit l'article 39 du CGI ?"
        on = None if name != "bm25" else ON
        retriever = stored(corpus, tmp_path, None, name)

        assert retriever.search(query, on, 5) == arm(corpus, name).search(query, on, 5)
        assert retriever.search(query, on, 5) == arm(corpus, name).search(query, on, 5)

    with pytest.raises(ValueError, match="date"):
        stored(corpus, tmp_path, None, "bm25").search("jeux", None, 5)


@pytest.mark.parametrize("name", [*DATED_ARMS, "regex-lookup"])
def test_a_hit_carries_the_prefix_of_its_chunk_apart_from_its_text(corpus, tmp_path, name):
    query = "Au 3 mai 2005, frais professionnels de l'article 83 du CGI"
    found = arm(corpus, name).search(query, ON, 5)
    retriever = stored(corpus, tmp_path, FakeReranker(), name)
    retriever.search(query, ON, 5)

    for hits in (found, retriever.search(query, ON, 5)):
        assert hits
        for hit in hits:
            row = corpus.connection.execute(
                "SELECT prefix, body FROM chunk WHERE hash = %s", [hit.chunk_hash]
            ).fetchone()
            assert (hit.context, hit.text) == row
            assert hit.context


class Templated(FakeEmbedder):
    """Says how it is fed, as the real wrapper does."""

    def __init__(self, query_template: str) -> None:
        self.spec = EmbedderSpec(name="test/fake", revision="0" * 40, query_template=query_template)


def test_a_changed_template_never_returns_an_old_result(corpus, tmp_path):
    reranker = Slow()
    for template in ("{text}", "Query: {text}", "Query: {text}"):
        stored(corpus, tmp_path, reranker, embedder=Templated(template)).search("jeux", ON, 5)

    assert reranker.calls == 2


def test_vectors_computed_again_never_return_an_old_result(corpus, tmp_path):
    reranker = Slow()
    stored(corpus, tmp_path, reranker).search("jeux", ON, 5)

    with corpus.connection.transaction(force_rollback=True):
        # Same chunks and counts, one vector replaced by another.
        corpus.connection.execute(
            "UPDATE chunk_embedding SET embedding = %s::halfvec WHERE hash = "
            "(SELECT min(hash) FROM chunk_embedding)",
            [str(corpus.embedder.encode_query("another").tolist())],
        )
        stored(corpus, tmp_path, reranker).search("jeux", ON, 5)

    assert reranker.calls == 2


def test_the_code_that_embeds_is_part_of_what_a_result_depends_on():
    names = {f"{path.parent.name}/{path.name}" for path in cache.SOURCES}

    assert {"index/spec.py", "index/model.py"} <= names


@pytest.mark.parametrize("present", ["none", "some"])
def test_an_arm_with_missing_vectors_is_refused_before_any_set_is_opened(corpus, tmp_path, present):
    dense = RetrievalConfiguration(arm="dense", embedder=corpus.embedder.key, reranker=None)
    total = corpus.connection.execute("SELECT count(DISTINCT hash) FROM chunk_version").fetchone()[
        0
    ]
    with corpus.connection.transaction(force_rollback=True):
        keep = "false" if present == "none" else "hash > (SELECT min(hash) FROM chunk_embedding)"
        corpus.connection.execute(f"DELETE FROM chunk_embedding WHERE NOT ({keep})")
        have = 0 if present == "none" else total - 1
        message = f"{corpus.embedder.key}.*{have} of {total}.*millesime.index.embed test/fake"

        with pytest.raises(MissingVectors, match=message):
            open_datasets(
                corpus.connection, "test", [(dense, None)], "final", tmp_path, root=tmp_path
            )
        with pytest.raises(MissingVectors, match=message):
            stored(corpus, tmp_path, None, "hybrid")

    # Nothing was read, so nothing was logged.
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize("names", [[BGE_M3.name], ["no/such/folder"]])
def test_a_tuned_arm_takes_a_local_model_only(names):
    with pytest.raises(ValueError, match="local model directory"):
        configurations(["hybrid+rerank+tuned"], names)


def test_a_tuned_arm_is_listed_with_the_local_model(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"weights")

    ((configuration, name),) = configurations(["hybrid+rerank+tuned"], [str(tmp_path)])

    assert name == str(tmp_path)
    assert configuration.embedder == EmbedderSpec(name=str(tmp_path), revision=None).key


def test_a_tuned_arm_is_not_built_on_a_base_model(corpus, tmp_path):
    base = FakeEmbedder()
    base.key = BGE_M3.key

    with pytest.raises(ValueError, match="local model directory"):
        stored(corpus, tmp_path, FakeReranker(), "hybrid+rerank+tuned", embedder=base)
