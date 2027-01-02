"""What a live server may be made to spend, and what it says it spent."""

import asyncio
import json
import threading
import time

import pytest
from api_fakes import QUESTION, Scripted, answer, events, scripted_llm, serve
from fastapi.testclient import TestClient

from millesime.api.budget import BudgetedTransport, Cancelled, DailyBudget, GuardedLLM
from millesime.api.live import paid_llm
from millesime.config import Settings
from millesime.llm import (
    LLMRequest,
    OutcomeUnknown,
    RetryableStatus,
    cost_nanousd,
    worst_case_input_tokens,
)

pytestmark = pytest.mark.db


@pytest.fixture
def make(small_corpus, connection, tmp_path):
    def build(replies=None, **options):
        return serve(small_corpus, tmp_path, replies, connection=connection, **options)

    return build


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr("millesime.llm.client._backoff", lambda attempt: 0.0)


def test_another_page_cannot_start_a_paid_call(make):
    served = make()
    client = TestClient(served.app)
    body = json.dumps({"question": QUESTION})

    # What an image tag, a link or a form of another site can send.
    assert client.get("/static-answer", params={"question": QUESTION}).status_code == 405
    for path in ("/static-answer", "/ask"):
        plain = client.post(path, content=body, headers={"content-type": "text/plain"})
        assert plain.status_code == 422, path
        foreign = client.post(
            path, json={"question": QUESTION}, headers={"sec-fetch-site": "cross-site"}
        )
        assert foreign.status_code == 403, path
    assert served.transport.sent == []


@pytest.mark.parametrize("site", ["same-origin", "same-site", "none"])
def test_the_page_itself_is_served(make, site):
    served = make({"answer": [answer()]})

    response = TestClient(served.app).post(
        "/static-answer", json={"question": QUESTION}, headers={"sec-fetch-site": site}
    )

    assert response.status_code == 200


def test_every_attempt_that_may_be_billed_counts_against_the_day(make):
    served = make({"answer": [OutcomeUnknown("timeout"), answer()]})

    final = events(TestClient(served.app).post("/ask", json={"question": QUESTION}))[-1][1]

    assert final["action"] == "answer"
    first, _ = served.transport.sent
    bound = cost_nanousd(first.model, worst_case_input_tokens(first), first.max_tokens)
    assert served.budget.spent_nanousd() == bound + round(final["cost_usd"] * 1e9)


def test_the_day_can_end_between_two_attempts(make):
    # Room for one worst case, not for two.
    served = make({"answer": [OutcomeUnknown("timeout"), answer()]}, daily_usd=0.003)

    stream = events(TestClient(served.app).post("/ask", json={"question": QUESTION}))

    assert "daily" in stream[-1][1]["message"]
    assert len(served.transport.sent) == 1


def test_a_stored_reply_is_not_passed_off_as_a_new_run(make):
    served = make({"answer": [answer()]})
    client = TestClient(served.app)

    first = events(client.post("/ask", json={"question": QUESTION}))[-1][1]
    again = events(client.post("/ask", json={"question": QUESTION}))[-1][1]

    assert (first["replayed"], again["replayed"]) == (False, True)
    assert first["cost_usd"] == again["cost_usd"] > 0
    assert served.budget.spent_nanousd() == round(first["cost_usd"] * 1e9)


def test_the_live_client_is_charged_to_the_day(monkeypatch, tmp_path):
    transport = Scripted({"answer": [answer()]})
    monkeypatch.setattr("millesime.api.live.AnthropicTransport", lambda env_file: transport)
    paths = {"local_dir": tmp_path, "recordings_dir": tmp_path / "recordings"}
    budget = DailyBudget(tmp_path / "api_spend.sqlite", 0.5)
    llm = paid_llm(Settings().model_copy(update=paths), budget)
    request = LLMRequest(
        model="claude-haiku-5-5", system="", prompt="?", max_tokens=10, stage="answer"
    )

    reply = llm.call(request)

    assert budget.spent_nanousd() == reply.cost_nanousd > 0


def test_a_client_that_leaves_during_a_wait_costs_nothing_more(tmp_path):
    transport = Scripted({"answer": [RetryableStatus(429, "slow down", retry_after=30.0)]})
    budget = DailyBudget(tmp_path / "api_spend.sqlite", 0.5)
    cancelled = threading.Event()
    llm = GuardedLLM(scripted_llm(BudgetedTransport(transport, budget), tmp_path), cancelled)
    request = LLMRequest(
        model="claude-haiku-5-5", system="", prompt="?", max_tokens=10, stage="answer"
    )
    leaving = threading.Timer(0.05, cancelled.set)
    started = time.monotonic()
    leaving.start()

    with pytest.raises(Cancelled):
        llm.call(request)

    assert time.monotonic() - started < 5
    assert len(transport.sent) == 1
    assert budget.spent_nanousd() == 0


async def _leave(app, path, incoming, asked):
    """POST a question, then disconnect once `asked` is set."""
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": [(b"content-type", b"application/json"), (b"host", b"127.0.0.1")],
        "client": ("127.0.0.1", 1),
        "server": ("127.0.0.1", 8100),
    }
    body = json.dumps({"question": QUESTION}).encode()
    incoming.put_nowait({"type": "http.request", "body": body, "more_body": False})

    async def send(message):
        pass

    call = asyncio.create_task(app(scope, incoming.get, send))
    while not asked.is_set():
        assert not call.done(), "the request ended before any search"
        await asyncio.sleep(0.01)
    incoming.put_nowait({"type": "http.disconnect"})
    await asyncio.sleep(0.5)
    return call


def test_a_client_that_leaves_stops_the_current_text_run(make):
    searching, release = threading.Event(), threading.Event()

    def held():
        searching.set()
        assert release.wait(10)

    served = make({"answer": [answer()]}, before_search=held)

    async def scenario():
        call = await _leave(served.app, "/static-answer", asyncio.Queue(), searching)
        release.set()
        await asyncio.wait_for(call, 10)

    asyncio.run(scenario())

    assert served.transport.sent == []
