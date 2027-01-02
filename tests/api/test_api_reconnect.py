"""The retriever outlives a lost connection, and loads its models once."""

import os

import psycopg
import pytest
from api_fakes import TODAY, Vectors, embed
from psycopg.conninfo import make_conninfo

from millesime.api.live import retriever
from millesime.api.shipped import Choice
from millesime.config import Settings
from millesime.retrieval.arms import HybridRerank

pytestmark = pytest.mark.db

QUERY = "taux de la taxe sur les jardins"


@pytest.fixture
def served(small_corpus, connection, monkeypatch, tmp_path):
    """The live retriever over models that count their loads, and a way to end its connection."""
    embed(connection)
    loads = []

    class Reranker:
        key = "fake"

        def __init__(self, local_dir):
            loads.append("reranker")

        def score(self, query, passages):
            return [1.0] * len(passages)

    def load_embedder(name):
        loads.append("embedder")
        return Vectors()

    monkeypatch.setattr("millesime.index.embed.load_embedder", load_embedder)
    monkeypatch.setattr("millesime.api.live.CrossEncoderReranker", Reranker)
    name = f"reconnect_test_{os.getpid()}"
    url = make_conninfo(small_corpus, application_name=name)
    settings = Settings().model_copy(update={"database_url": url, "local_dir": tmp_path})

    def kill():
        ended = connection.execute(
            "SELECT pg_terminate_backend(pid, 5000) FROM pg_stat_activity "
            "WHERE application_name = %s",
            [name],
        ).fetchall()
        assert ended == [(True,)]

    return retriever(settings, Choice(retriever="hybrid+rerank")), kill, loads


def test_the_next_search_after_a_lost_connection_answers(served):
    search, kill, loads = served
    before = search.search(QUERY, TODAY, 3)
    assert before

    for _ in range(2):
        kill()
        assert search.search(QUERY, TODAY, 3) == before

    assert sorted(loads) == ["embedder", "reranker"]


def test_a_database_still_down_is_raised_and_a_later_search_answers(served, monkeypatch):
    search, kill, _ = served
    kill()

    def refused(*args, **kwargs):
        raise psycopg.OperationalError("connection refused")

    with monkeypatch.context() as patch:
        patch.setattr(psycopg, "connect", refused)
        with pytest.raises(psycopg.OperationalError, match="refused"):
            search.search(QUERY, TODAY, 3)

    assert search.search(QUERY, TODAY, 3)


@pytest.mark.parametrize("error", [ValueError("no"), psycopg.errors.QueryCanceled("no")])
def test_an_error_that_is_no_lost_connection_is_not_retried(served, monkeypatch, error):
    search, _, _ = served
    calls = []

    def fail(*args):
        calls.append(args)
        raise error

    monkeypatch.setattr(HybridRerank, "search", fail)

    with pytest.raises(type(error)) as raised:
        search.search(QUERY, TODAY, 3)

    assert raised.value is error
    assert len(calls) == 1
