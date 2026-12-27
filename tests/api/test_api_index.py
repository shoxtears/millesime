"""Live mode searches vectors and chunks: with some missing it would answer from part of the law."""

import psycopg
import pytest
from api_fakes import embed

from millesime.api.live import check_index, live_backend
from millesime.api.settings import ApiSettings
from millesime.api.shipped import Choice, Shipped
from millesime.config import Settings
from millesime.index.spec import BGE_M3

pytestmark = pytest.mark.db


@pytest.fixture
def scratch(connection):
    """Changes that are undone at the end."""
    with connection.transaction():
        yield connection
        raise psycopg.Rollback


def test_a_complete_index_passes(scratch):
    embed(scratch)

    check_index(scratch, BGE_M3.name)


def test_a_chunk_without_a_vector_is_refused(scratch):
    embed(scratch)
    scratch.execute(
        "DELETE FROM chunk_embedding WHERE hash = (SELECT hash FROM chunk_version LIMIT 1)"
    )

    with pytest.raises(ValueError, match=r"millesime\.index\.embed"):
        check_index(scratch, BGE_M3.name)


def test_a_version_that_was_not_chunked_is_refused(scratch):
    embed(scratch)
    scratch.execute("DELETE FROM chunk_version WHERE version_id = 'NEW900'")

    with pytest.raises(ValueError, match=r"1 version.*make index"):
        check_index(scratch, BGE_M3.name)


def test_a_store_ingested_and_never_indexed_is_refused(scratch):
    scratch.execute("DELETE FROM chunk_version")

    with pytest.raises(ValueError, match="make index"):
        check_index(scratch, BGE_M3.name)


def test_live_startup_checks_before_it_loads_a_model(small_corpus, monkeypatch, tmp_path):
    with psycopg.connect(small_corpus, autocommit=True) as connection:
        connection.execute("DELETE FROM chunk_embedding")
    monkeypatch.setattr("millesime.api.live.retrievers", lambda *a: pytest.fail("loaded"))
    settings = Settings().model_copy(update={"database_url": small_corpus, "local_dir": tmp_path})

    with pytest.raises(ValueError, match=r"millesime\.index\.embed"):
        live_backend(settings, ApiSettings(mode="live"), Shipped(Choice(), False, None))
