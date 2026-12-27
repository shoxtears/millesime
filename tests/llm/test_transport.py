"""The wire format, checked against a local mock of the Messages API."""

import json
from pathlib import Path

import anthropic
import httpx2
import pytest
from fakes import request

from millesime.llm import AnthropicTransport, OutcomeUnknown, RetryableStatus
from millesime.llm.errors import RequestRejected

MESSAGE = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude-haiku-5-5",
    "content": [
        {"type": "thinking", "thinking": "hmm", "signature": "s"},
        {"type": "text", "text": "15 %"},
    ],
    "stop_reason": "refusal",
    "stop_sequence": None,
    "usage": {"input_tokens": 12, "output_tokens": 34},
}


def transport(tmp_path: Path, handler) -> AnthropicTransport:
    env_file = tmp_path / "keys.env"
    env_file.write_text("ANTHROPIC_API_KEY=sk-ant-test\n")
    client = httpx2.Client(transport=httpx2.MockTransport(handler))
    return AnthropicTransport(env_file, http_client=client)


def test_send_puts_effort_and_schema_together_and_reads_only_text(tmp_path: Path):
    bodies: list[dict[str, object]] = []

    def answer(http: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(http.content))
        return httpx2.Response(200, json=MESSAGE)

    schema = {"type": "object", "properties": {}, "additionalProperties": False}
    reply = transport(tmp_path, answer).send(
        request(effort="high", json_schema=schema), timeout=600
    )

    assert (reply.text, reply.stop_reason) == ("15 %", "refusal")
    assert (reply.input_tokens, reply.output_tokens) == (12, 34)
    (body,) = bodies
    assert body["output_config"] == {
        "effort": "high",
        "format": {"type": "json_schema", "schema": schema},
    }
    assert set(body) == {"model", "max_tokens", "system", "messages", "output_config"}


def test_rate_limit_carries_retry_after_and_is_not_retried_by_the_sdk(tmp_path: Path):
    calls: list[str] = []

    def limited(http: httpx2.Request) -> httpx2.Response:
        calls.append(http.url.path)
        error = {"type": "rate_limit_error", "message": "slow down"}
        return httpx2.Response(
            429, headers={"retry-after": "7"}, json={"type": "error", "error": error}
        )

    with pytest.raises(RetryableStatus) as raised:
        transport(tmp_path, limited).send(request(), timeout=600)

    assert (raised.value.status, raised.value.retry_after) == (429, 7.0)
    assert len(calls) == 1


def test_dropped_connection_has_an_unknown_outcome(tmp_path: Path):
    def drop(http: httpx2.Request) -> httpx2.Response:
        raise httpx2.ReadError("connection reset")

    with pytest.raises(OutcomeUnknown):
        transport(tmp_path, drop).send(request(), timeout=600)


def test_batch_results_are_read_back_by_custom_id(tmp_path: Path):
    lines = [
        {"custom_id": "b", "result": {"type": "expired"}},
        {"custom_id": "a", "result": {"type": "succeeded", "message": MESSAGE}},
    ]
    batch = {
        "id": "msgbatch_1",
        "type": "message_batch",
        "processing_status": "ended",
        "request_counts": {
            "processing": 0,
            "succeeded": 1,
            "errored": 0,
            "canceled": 0,
            "expired": 1,
        },
        "created_at": "2026-12-27T00:00:00Z",
        "expires_at": "2026-12-28T00:00:00Z",
        "results_url": "https://api.anthropic.com/v1/messages/batches/msgbatch_1/results",
    }

    def serve(http: httpx2.Request) -> httpx2.Response:
        if http.url.path.endswith("/results"):
            return httpx2.Response(200, text="".join(json.dumps(line) + "\n" for line in lines))
        return httpx2.Response(200, json=batch)

    api = transport(tmp_path, serve)

    assert api.submit_batch({"a": request("a"), "b": request("b")}) == "msgbatch_1"
    assert api.batch_ended("msgbatch_1")
    items = {item.custom_id: item for item in api.batch_results("msgbatch_1")}
    assert items["a"].reply is not None
    assert items["a"].reply.text == "15 %"
    assert (items["b"].reply, items["b"].error) == (None, "expired")


SECRET = "sk-ant-test"


def reachable(error: BaseException) -> list[object]:
    """Everything found by following `__cause__`, `__context__` and `args`."""
    found: list[object] = []
    queue: list[object] = [error]
    while queue:
        item = queue.pop()
        if any(item is seen for seen in found):
            continue
        found.append(item)
        if isinstance(item, BaseException):
            queue += [item.__cause__, item.__context__, *item.args]
    return found


def rejected(http: httpx2.Request) -> httpx2.Response:
    error = {"type": "invalid_request_error", "message": f"bad key {SECRET}"}
    return httpx2.Response(400, json={"type": "error", "error": error})


def dropped(http: httpx2.Request) -> httpx2.Response:
    raise httpx2.ReadError(f"reset while sending {SECRET}")


CALLS = {
    "send": lambda api: api.send(request(), timeout=600),
    "submit": lambda api: api.submit_batch({"a": request("a")}),
    "ended": lambda api: api.batch_ended("msgbatch_1"),
    "results": lambda api: list(api.batch_results("msgbatch_1")),
}


@pytest.mark.parametrize("handler", [rejected, dropped])
@pytest.mark.parametrize("call", CALLS)
def test_a_raised_error_leads_to_nothing_that_holds_the_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, handler, call: str
):
    monkeypatch.setattr("time.sleep", lambda seconds: None)

    with pytest.raises((RequestRejected, OutcomeUnknown)) as raised:
        CALLS[call](transport(tmp_path, handler))

    for item in reachable(raised.value):
        assert not isinstance(item, anthropic.AnthropicError | httpx2.HTTPError)
        assert SECRET not in str(item)
