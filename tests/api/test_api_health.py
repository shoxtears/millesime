"""`/health` says whether the database answers, and nothing about where it is."""

import psycopg
import pytest
from api_fakes import TODAY, declared, matches, serve
from fastapi.testclient import TestClient
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from millesime.api.app import create_app
from millesime.api.settings import ApiSettings

pytestmark = pytest.mark.db


def test_a_database_that_is_down_is_503_without_its_address(small_corpus, tmp_path, connection):
    backend = serve(small_corpus, tmp_path, connection=connection).backend
    down = make_conninfo(small_corpus, host="127.0.0.1", port=1, password="s3cret-word")
    app = create_app(backend, database_url=down, corpus_date=TODAY, settings=ApiSettings())

    response = TestClient(app).get("/health")

    assert response.status_code == 503
    body = response.json()
    matches(app, declared(app, "/health", status=503)[0], body)
    assert (body["status"], body["searches"], body["mode"]) == ("unavailable", False, "live")
    assert body["corpus_date"] == TODAY.isoformat()
    assert "database is not answering" in body["message"]
    said = conninfo_to_dict(down)
    for secret in ("127.0.0.1", "s3cret-word", "port", str(said["dbname"]), str(said["user"])):
        assert secret not in response.text


def test_health_is_ok_again_when_the_database_is_back(
    small_corpus, tmp_path, connection, monkeypatch
):
    client = TestClient(serve(small_corpus, tmp_path, connection=connection).app)

    def refused(*args, **kwargs):
        raise psycopg.OperationalError("connection refused")

    with monkeypatch.context() as patch:
        patch.setattr(psycopg, "connect", refused)
        assert client.get("/health").status_code == 503
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert (body["status"], body["searches"]) == ("ok", True)
    assert "message" not in body
