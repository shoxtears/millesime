"""The corpus ends on a date: text given for a later one says that it may still change."""

from datetime import date

import pytest
from api_fakes import TODAY, declared, matches, serve
from fastapi.testclient import TestClient

from millesime.agent.outcome import Outcome
from millesime.api.safety import present
from millesime.dates import AsOf
from millesime.schema import Answer
from millesime.store.query import Store

pytestmark = pytest.mark.db


@pytest.fixture
def served(small_corpus, connection, tmp_path):
    return serve(small_corpus, tmp_path, connection=connection)


def get(served, path, **params):
    response = TestClient(served.app).get(f"/articles/{path}", params=params)
    assert response.status_code == 200
    return response.json()


def test_an_article_is_labelled_from_the_day_after_the_horizon(served):
    on_horizon = get(served, "CID-900", as_of="2026-08-05")
    after = get(served, "CID-900", as_of="2026-08-06")

    matches(served.app, declared(served.app, "/articles/{cid}")[0], after)
    assert (on_horizon["beyond_corpus"], on_horizon["notice"]) == (False, "")
    assert after["beyond_corpus"] is True
    assert after["notice"] == (
        "The corpus ends on 2026-08-05; this is the text enacted so far for 2026-08-06, "
        "and later laws may change it."
    )


@pytest.mark.parametrize(
    ("first", "second"), [("2012-03-01", "2027-01-01"), ("2027-01-01", "2012-03-01")]
)
def test_a_diff_is_labelled_when_either_date_is_past_the_horizon(served, first, second):
    body = get(served, "CID-900/diff", **{"from": first, "to": second})

    matches(served.app, declared(served.app, "/articles/{cid}/diff")[0], body)
    assert body["beyond_corpus"] is True
    assert "enacted so far for 2027-01-01" in body["notice"]
    assert "2012-03-01" not in body["notice"]


def test_a_diff_within_the_corpus_is_not_labelled(served):
    body = get(served, "CID-900/diff", **{"from": "2012-03-01", "to": "2026-08-05"})

    assert (body["beyond_corpus"], body["notice"]) == (False, "")


def test_the_timeline_labels_the_periods_that_start_after_the_horizon(served):
    body = get(served, "CID-902/timeline")

    matches(served.app, declared(served.app, "/articles/{cid}/timeline")[0], body)
    now, later = body["periods"]
    assert (now["beyond_corpus"], now["notice"]) == (False, "")
    assert later["beyond_corpus"] is True
    assert "enacted so far for 2027-01-01" in later["notice"]


def test_a_refusal_to_compare_with_a_future_date_is_shown_with_both_dates(connection):
    dates = (date(2026, 8, 5), date(2027, 1, 1))
    reason = "Le corpus s'arrête au 5 août 2026 : le droit au 1er janvier 2027 reste inconnu."
    outcome = Outcome(
        question="Comparez le taux d'aujourd'hui avec celui du 1er janvier 2027.",
        as_of=AsOf(kind="future", dates=dates, evidence=(), confidence=1.0, source="parser"),
        answer=Answer(action="refuse", reason=reason),
        violations=(),
        hits=(),
        steps=(),
        cost_nanousd=0,
        latency_ms=0,
        stopped_by=None,
    )
    assert dates[0] == TODAY

    shown = present(outcome, store=Store(connection), gate=None)

    assert (shown.action, shown.dates) == ("refuse", dates)
    assert shown.message.endswith(reason)
    assert shown.decision.shown is False


@pytest.mark.parametrize(("on", "said"), [("2027-01-01", True), ("2012-01-01", False)])
def test_no_article_past_the_horizon_says_where_the_corpus_ends(served, on, said):
    response = TestClient(served.app).get("/articles/CID-901", params={"as_of": on})

    assert response.status_code == 404
    assert ("corpus ends on 2026-08-05" in response.json()["message"]) is said
