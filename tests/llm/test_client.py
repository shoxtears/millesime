import os
import threading
import time
from pathlib import Path

import httpx2
import pytest
from fakes import FakeTransport, request

from millesime.llm import (
    LLM,
    AnthropicTransport,
    MissingKey,
    OutcomeUnknown,
    RecordingMissing,
    RecordStore,
    RequestRejected,
    RetryableStatus,
    SpendLedger,
    cost_nanousd,
    worst_case_input_tokens,
)
from millesime.llm.client import Cancelled

SECRET = "sk-ant-test-0123456789"


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("millesime.llm.client.time.sleep", lambda seconds: None)


def live(transport: FakeTransport, ledger: SpendLedger, records: RecordStore) -> LLM:
    return LLM(mode="live", ledger=ledger, records=records, transport=transport)


def test_live_call_is_charged_once_then_replayed(ledger: SpendLedger, records: RecordStore):
    transport = FakeTransport()
    llm = live(transport, ledger, records)

    first = llm.call(request())
    second = llm.call(request(stage="other"))

    assert len(transport.sent) == 1
    assert (first.replayed, second.replayed) == (False, True)
    assert first.cost_nanousd == second.cost_nanousd == cost_nanousd("claude-haiku-5-5", 100, 20)
    (line,) = ledger.summary()
    assert (line.settled_nanousd, line.open_nanousd) == (first.cost_nanousd, 0)


def test_replay_needs_no_key(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    ledger: SpendLedger,
    records: RecordStore,
):
    recorded = live(FakeTransport(), ledger, records).call(request())
    monkeypatch.setenv("MILLESIME_ENV_FILE", str(tmp_path / "absent.env"))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    offline = LLM(mode="replay", ledger=None, records=records)

    answer = offline.call(request())

    assert (answer.text, answer.replayed) == (recorded.text, True)
    with pytest.raises(RecordingMissing) as error:
        offline.call(request("jamais demandé", stage="judge"))
    assert "judge" in str(error.value)
    assert request("jamais demandé").key() in str(error.value)


def test_timeout_is_charged_in_full(ledger: SpendLedger, records: RecordStore):
    transport = FakeTransport(failures=[OutcomeUnknown("timed out")])

    answer = live(transport, ledger, records).call(request())

    bound = cost_nanousd("claude-haiku-5-5", worst_case_input_tokens(request()), 1000)
    (line,) = ledger.summary()
    assert (line.calls, line.open_nanousd) == (2, 0)
    assert line.settled_nanousd == bound + answer.cost_nanousd


def test_rate_limit_releases_reservation_and_retries(ledger: SpendLedger, records: RecordStore):
    transport = FakeTransport(
        failures=[RetryableStatus(429, "slow down", retry_after=2.0), RetryableStatus(529, "busy")]
    )

    answer = live(transport, ledger, records).call(request())

    assert len(transport.sent) == 3
    (line,) = ledger.summary()
    assert (line.calls, line.settled_nanousd, line.open_nanousd) == (1, answer.cost_nanousd, 0)


def test_retries_stop_after_four_attempts(ledger: SpendLedger, records: RecordStore):
    transport = FakeTransport(failures=[RetryableStatus(500, "boom") for _ in range(5)])

    with pytest.raises(RetryableStatus):
        live(transport, ledger, records).call(request())

    assert len(transport.sent) == 4
    assert ledger.summary() == []


@pytest.mark.parametrize(("asked", "waited"), [(60.0, 60.0), (2.5, 2.5), (-3.0, 0.0)])
def test_retry_after_up_to_the_cap_is_waited_for(
    monkeypatch: pytest.MonkeyPatch,
    ledger: SpendLedger,
    records: RecordStore,
    asked: float,
    waited: float,
):
    waits: list[float] = []
    monkeypatch.setattr("millesime.llm.client.time.sleep", waits.append)
    transport = FakeTransport(failures=[RetryableStatus(429, "slow down", retry_after=asked)])

    live(transport, ledger, records).call(request())

    assert (waits, len(transport.sent)) == ([waited], 2)


def test_retry_after_above_the_cap_is_not_waited_for(ledger: SpendLedger, records: RecordStore):
    transport = FakeTransport(failures=[RetryableStatus(429, "slow down", retry_after=61.0)])

    with pytest.raises(RetryableStatus):
        live(transport, ledger, records).call(request())

    assert len(transport.sent) == 1
    assert ledger.summary() == []


def test_cancelling_ends_the_wait_and_sends_nothing_more(ledger: SpendLedger, records: RecordStore):
    transport = FakeTransport(failures=[RetryableStatus(429, "slow down", retry_after=30.0)])
    cancelled = threading.Event()
    leaving = threading.Timer(0.05, cancelled.set)
    started = time.monotonic()
    leaving.start()

    with pytest.raises(Cancelled):
        live(transport, ledger, records).call(request(), cancelled=cancelled)

    assert time.monotonic() - started < 5
    assert len(transport.sent) == 1
    assert ledger.summary() == []


def test_rejected_request_is_released_and_not_retried(ledger: SpendLedger, records: RecordStore):
    transport = FakeTransport(failures=[RequestRejected(400, "bad schema")])

    with pytest.raises(RequestRejected):
        live(transport, ledger, records).call(request())

    assert len(transport.sent) == 1
    assert ledger.summary() == []


def test_map_keeps_input_order_and_sends_duplicates_once(ledger: SpendLedger, records: RecordStore):
    transport = FakeTransport()

    answers = live(transport, ledger, records).map([request(p) for p in ["a", "b", "a"]])

    assert [answer.text for answer in answers] == ["réponse: a", "réponse: b", "réponse: a"]
    assert len(transport.sent) == 2


def test_missing_key_names_the_file_not_its_content(tmp_path: Path):
    env_file = tmp_path / "keys.env"
    env_file.write_text(f"OTHER_SECRET={SECRET}\n")

    with pytest.raises(MissingKey) as error:
        AnthropicTransport(env_file)

    assert str(env_file) in str(error.value)
    assert SECRET not in str(error.value)


def test_error_text_never_contains_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, ledger: SpendLedger, records: RecordStore
):
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://example.invalid")
    env_file = tmp_path / "keys.env"
    env_file.write_text(f"ANTHROPIC_API_KEY={SECRET}\n")
    seen: list[str] = []

    def echo_key(http: httpx2.Request) -> httpx2.Response:
        # The environment may point the SDK elsewhere; the key only ever goes to Anthropic.
        assert http.url.host == "api.anthropic.com"
        seen.append(http.headers["authorization"].removeprefix("Bearer "))
        error = {"type": "authentication_error", "message": f"bad key {seen[-1]}"}
        return httpx2.Response(401, json={"type": "error", "error": error})

    transport = AnthropicTransport(
        env_file, http_client=httpx2.Client(transport=httpx2.MockTransport(echo_key))
    )
    llm = LLM(mode="live", ledger=ledger, records=records, transport=transport)

    with pytest.raises(RequestRejected) as error:
        llm.call(request())

    assert seen == [SECRET]
    assert SECRET not in f"{error.value!s} {error.value!r}"
    assert error.value.__cause__ is None
    assert error.value.__suppress_context__
    assert os.environ.get("ANTHROPIC_API_KEY") != SECRET
