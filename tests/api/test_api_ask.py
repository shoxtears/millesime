import asyncio
import json
import logging
import threading
from datetime import date

import pytest
from api_fakes import (
    NEW,
    OLD,
    QUESTION,
    answer,
    claim,
    declared,
    events,
    local_client,
    matches,
    serve,
)

from millesime.abstain.gate import Gate
from millesime.api.budget import DailyBudget, DailyLimit
from millesime.llm import RequestRejected

pytestmark = pytest.mark.db

PLAN = {"queries": [], "articles": []}
SUFFICIENT = {"sufficient": True, "labels": ["P1"], "articles": [], "query": ""}
# Shows an answer both samples agree on, and withholds any other.
GATE = Gate(
    system="single_pass",
    features=("agreement",),
    means=(0.0,),
    scales=(1.0,),
    weights=(-10.0,),
    intercept=5.0,
    threshold=0.5,
    version="test-gate",
)


@pytest.fixture
def make(small_corpus, connection, tmp_path):
    def build(replies=None, **options):
        return serve(small_corpus, tmp_path, replies, connection=connection, **options)

    return build


def ask(served, **body):
    response = local_client(served.app).post("/ask", json={"question": QUESTION, **body})
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    return events(response)


def test_steps_come_first_then_the_verified_answer(make):
    served = make({"plan": [PLAN], "evidence": [SUFFICIENT], "answer": [answer()]}, system="agent")

    stream = ask(served)

    assert [name for name, _ in stream] == ["step"] * 6 + ["answer"]
    assert [data["node"] for _, data in stream[:-1]] == [
        "resolve_date",
        "plan",
        "search",
        "judge_evidence",
        "answer",
        "verify",
    ]
    step, final = stream[4][1], stream[-1][1]
    matches(served.app, "StepEvent", step)
    matches(served.app, "Answered", final)
    assert set(declared(served.app, "/ask", "post")) == {"StepEvent", "Answered", "ErrorEvent"}
    assert step["cost_usd"] > 0
    (shown,) = final["claims"]
    assert (shown["version_id"], shown["value"], shown["valid_to"]) == (
        "OLD900",
        "12",
        "2015-01-01",
    )
    assert OLD[shown["quote_start"] : shown["quote_end"]] == shown["quote"]
    assert final["action"] == "answer"
    assert final["decision"] == {
        "shown": True,
        "withheld_by": None,
        "gate": None,
        "threshold": None,
        "score": None,
    }
    assert final["cost_usd"] == pytest.approx(sum(d["cost_usd"] for _, d in stream[:-1]))


def test_a_claim_the_verifier_rejects_is_not_shown(make):
    served = make({"answer": [answer(claim(value="99"))]})

    final = ask(served)[-1][1]

    assert (final["action"], final["claims"]) == ("refuse", [])
    assert final["decision"]["withheld_by"] == "verifier"
    assert [v["code"] for v in final["violations"]] == ["amount_not_in_quote"]
    assert "99" not in json.dumps(final)


def test_an_amount_in_the_reason_of_a_refusal_is_not_passed_on(make):
    served = make({"answer": [{"action": "refuse", "claims": [], "reason": "C'est 99 %."}]})

    final = ask(served)[-1][1]

    assert final["action"] == "refuse"
    assert "99" not in final["message"]


@pytest.mark.parametrize(
    ("second", "shown"), [(answer(), True), (answer(claim(value="13")), False)]
)
def test_the_gate_reads_a_second_sample(make, second, shown):
    served = make({"answer": [answer(), second]}, gate=GATE)

    stream = ask(served)

    final = stream[-1][1]
    assert final["decision"]["shown"] is shown
    assert final["decision"]["withheld_by"] == (None if shown else "gate")
    assert final["decision"]["gate"] == "test-gate"
    assert {data["run"] for name, data in stream if name == "step"} == {
        "answer",
        "second_sample",
    }
    assert [request.sample for request in served.transport.sent] == [0, 1]


@pytest.mark.parametrize(
    ("host", "status"),
    [("localhost:8100", 200), ("127.0.0.1:8100", 200), ("api:8100", 200), ("evil.example", 400)],
)
def test_only_local_names_are_served(make, host, status):
    served = make({"answer": [answer()]})

    response = local_client(served.app).post(
        "/ask", json={"question": QUESTION}, headers={"host": host}
    )

    assert response.status_code == status
    assert (served.transport.sent == []) == (status == 400)


def test_today_moves_what_current_means(make):
    served = make({"answer": [answer(claim(value="12", on="2014-06-01"))]})
    response = local_client(served.app).post(
        "/ask",
        json={
            "question": "Quel est le taux actuel de la taxe sur les jardins ?",
            "today": "2014-06-01",
        },
    )

    assert events(response)[-1][1]["claims"][0]["version_id"] == "OLD900"


@pytest.mark.parametrize(
    "body",
    [{"question": "x" * 1001}, {"question": ""}, {"question": QUESTION, "today": "2030-01-01"}],
)
def test_refuses_a_request_before_any_run(make, body):
    served = make()

    assert local_client(served.app).post("/ask", json=body).status_code == 422
    assert served.transport.sent == []


def test_the_daily_limit_sends_nothing(make):
    served = make(daily_usd=0.000001)

    stream = ask(served)

    assert stream[-1][0] == "error"
    matches(served.app, "ErrorEvent", stream[-1][1])
    assert "daily" in stream[-1][1]["message"]
    assert served.transport.sent == []


def test_the_day_is_charged_the_cost_of_the_calls_and_no_more(make):
    served = make({"answer": [answer()]})

    final = ask(served)[-1][1]

    assert served.budget.spent_nanousd() == round(final["cost_usd"] * 1e9) > 0


def test_the_daily_limit_outlives_the_server_and_ends_with_the_day(tmp_path):
    path = tmp_path / "spent.sqlite"
    days = [date(2026, 8, 5)]
    budget = DailyBudget(path, 0.000001, today=lambda: days[0])
    budget.reserve(900)

    with pytest.raises(DailyLimit):
        DailyBudget(path, 0.000001, today=lambda: days[0]).reserve(200)

    days[0] = date(2026, 8, 6)
    assert budget.reserve(200) == "2026-08-06"


def test_an_error_is_told_plainly(make, caplog):
    served = make({"answer": [RequestRejected(400, "bad key sk-ant-SECRET")]})

    with caplog.at_level(logging.DEBUG):
        response = local_client(served.app).post("/ask", json={"question": QUESTION})

    assert events(response)[-1] == ("error", {"message": "The model service failed."})
    assert "SECRET" not in response.text + caplog.text


def test_static_answer_reads_the_current_text_only(make):
    served = make({"answer": [answer(claim(value="15", quote=NEW, on="2026-08-05"))]})

    response = local_client(served.app).post("/static-answer", json={"question": QUESTION})

    body = response.json()
    matches(served.app, declared(served.app, "/static-answer", "post")[0], body)
    assert body["dates"] == ["2026-08-05"]
    assert body["claims"][0]["version_id"] == "NEW900"
    assert "15 %" in body["message"]
    # The question asks for 2012, whose version says 12 %.
    (seen,) = body["claims"][0]["standing"]
    assert (seen["date"], seen["result"], seen["version_id"]) == (
        "2012-03-01",
        "not_stated",
        "OLD900",
    )
    (request,) = served.transport.sent
    assert "Dates demandées" not in request.prompt
    assert "en_vigueur" not in request.prompt
    assert "vigueur" not in request.system


def test_static_answer_is_bounded_too(make):
    served = make(daily_usd=0.000001)
    client = local_client(served.app)

    assert client.post("/static-answer", json={"question": QUESTION}).status_code == 503
    assert client.post("/static-answer", json={"question": "x" * 1001}).status_code == 422
    assert served.transport.sent == []


async def _call(app, question, incoming, outgoing):
    body = json.dumps({"question": question}).encode()
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/ask",
        "raw_path": b"/ask",
        "query_string": b"",
        "root_path": "",
        "headers": [(b"content-type", b"application/json"), (b"host", b"127.0.0.1")],
        "client": ("127.0.0.1", 1),
        "server": ("127.0.0.1", 8100),
    }
    incoming.put_nowait({"type": "http.request", "body": body, "more_body": False})

    async def send(message):
        outgoing.put_nowait(message)

    await app(scope, incoming.get, send)


def test_a_client_that_disconnects_stops_the_run_and_keeps_its_slot_until_then(make):
    served = make(
        {"plan": [PLAN], "evidence": [SUFFICIENT], "answer": [answer()]},
        system="agent",
        max_runs=1,
    )
    served.transport.hold = "evidence"

    async def scenario():
        incoming, outgoing = asyncio.Queue(), asyncio.Queue()
        call = asyncio.create_task(_call(served.app, QUESTION, incoming, outgoing))
        while b"event: step" not in (await outgoing.get()).get("body", b""):
            pass
        while "evidence" not in served.transport.stages():
            await asyncio.sleep(0.01)
        incoming.put_nowait({"type": "http.disconnect"})
        await asyncio.wait_for(call, 10)

    asyncio.run(scenario())
    busy = ask(served)
    served.transport.release.set()
    for thread in threading.enumerate():
        if thread.name.startswith("millesime-run"):
            thread.join(10)

    assert busy[-1][0] == "error"
    assert "as many questions" in busy[-1][1]["message"]
    assert served.transport.stages() == ["plan", "evidence"]
