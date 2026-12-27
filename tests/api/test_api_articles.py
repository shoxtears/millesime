import pytest
from api_fakes import NEW, OLD, declared, matches, serve
from fastapi.testclient import TestClient

pytestmark = pytest.mark.db


@pytest.fixture
def served(small_corpus, connection, tmp_path):
    return serve(small_corpus, tmp_path, connection=connection)


def get(served, path, **params):
    return TestClient(served.app).get(path, params=params)


def test_article_in_force_on_a_date(served):
    response = get(served, "/articles/CID-900", as_of="2012-03-01")

    assert response.status_code == 200
    matches(served.app, declared(served.app, "/articles/{cid}")[0], response.json())
    assert response.json()["text"] == OLD
    assert response.json()["version_id"] == "OLD900"
    assert response.json()["valid_to"] == "2015-01-01"


@pytest.mark.parametrize(
    ("cid", "on", "reason"),
    [
        ("CID-901", "1999-12-31", "not_yet_created"),
        ("CID-901", "2006-06-01", "gap_in_corpus"),
        ("CID-901", "2012-01-01", "ended"),
        ("NOWHERE", "2012-01-01", "unknown_article"),
    ],
)
def test_no_article_says_why(served, cid, on, reason):
    response = get(served, f"/articles/{cid}", as_of=on)

    assert response.status_code == 404
    matches(served.app, declared(served.app, "/articles/{cid}", status=404)[0], response.json())
    assert response.json()["reason"] == reason


def test_timeline_lists_the_periods(served):
    response = get(served, "/articles/CID-901/timeline")

    matches(served.app, declared(served.app, "/articles/{cid}/timeline")[0], response.json())
    assert [(p["valid_from"], p["valid_to"]) for p in response.json()["periods"]] == [
        ("2000-01-01", "2005-01-01"),
        ("2008-01-01", "2012-01-01"),
    ]
    assert get(served, "/articles/NOWHERE/timeline").status_code == 404


def test_diff_marks_the_amounts_that_changed(served):
    response = get(served, "/articles/CID-900/diff", **{"from": "2012-03-01", "to": "2016-03-01"})

    body = response.json()
    matches(served.app, declared(served.app, "/articles/{cid}/diff")[0], body)
    changed = [s for s in body["segments"] if s["kind"] != "equal"]
    assert [(s["kind"], s["text"]) for s in changed] == [("delete", "12"), ("insert", "15")]
    assert all(s["amounts"] == [{"start": 0, "end": 2}] for s in changed)
    old = " ".join(s["text"] for s in body["segments"] if s["kind"] != "insert")
    new = " ".join(s["text"] for s in body["segments"] if s["kind"] != "delete")
    assert (old, new) == (OLD, NEW)


def test_health_says_what_is_shipped(served):
    response = get(served, "/health")

    matches(served.app, declared(served.app, "/health")[0], response.json())
    assert response.json()["mode"] == "live"
    assert response.json()["corpus_date"] == "2026-08-05"
    assert response.json()["gate"].startswith("no gate")
    assert response.json()["threshold"] is None


def test_every_route_is_in_the_schema(served):
    assert set(served.app.openapi()["paths"]) == {
        "/ask",
        "/static-answer",
        "/articles/{cid}",
        "/articles/{cid}/timeline",
        "/articles/{cid}/diff",
        "/health",
        "/questions",
    }
