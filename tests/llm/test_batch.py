from pathlib import Path

import pytest
from fakes import FakeTransport, request

from millesime.llm import (
    LLM,
    BatchItemsFailed,
    BudgetExceeded,
    LLMRequest,
    RecordStore,
    SpendLedger,
    cost_nanousd,
)

REQUESTS: list[LLMRequest] = [request(prompt) for prompt in ["a", "b", "c"]]
ITEM_COST = cost_nanousd("claude-haiku-5-5", 100, 20, batch=True)


def live(transport: FakeTransport, ledger: SpendLedger, records: RecordStore) -> LLM:
    return LLM(mode="live", ledger=ledger, records=records, transport=transport)


def test_batch_maps_results_by_id_and_resumes_open_batch(ledger: SpendLedger, records: RecordStore):
    transport = FakeTransport(ended=False)

    with pytest.raises(KeyboardInterrupt):
        live(transport, ledger, records).batch(REQUESTS)
    transport.ended = True
    answers = live(transport, ledger, records).batch(REQUESTS)

    assert list(transport.batches) == ["batch-1"]
    assert [answer.text for answer in answers] == ["réponse: a", "réponse: b", "réponse: c"]
    (line,) = ledger.summary()
    assert (line.calls, line.settled_nanousd, line.open_nanousd) == (3, 3 * ITEM_COST, 0)


def test_batch_sends_only_what_is_not_recorded(ledger: SpendLedger, records: RecordStore):
    transport = FakeTransport()
    llm = live(transport, ledger, records)
    llm.call(REQUESTS[1])

    answers = llm.batch([*REQUESTS, REQUESTS[0]])

    assert sorted(r.prompt for r in transport.batches["batch-1"].values()) == ["a", "c"]
    assert [answer.replayed for answer in answers] == [False, True, False, False]
    assert llm.batch(REQUESTS)[0].replayed
    assert len(transport.batches) == 1


def test_batch_records_successes_before_reporting_failures(
    ledger: SpendLedger, records: RecordStore
):
    transport = FakeTransport(failing_prompts={"b"})

    with pytest.raises(BatchItemsFailed) as error:
        live(transport, ledger, records).batch(REQUESTS)

    assert error.value.keys == [REQUESTS[1].key()]
    (line,) = ledger.summary()
    assert (line.settled_nanousd, line.open_nanousd) == (2 * ITEM_COST, 0)
    replay = LLM(mode="replay", ledger=None, records=records)
    assert replay.batch([REQUESTS[0], REQUESTS[2]])[1].text == "réponse: c"


def test_batch_over_budget_submits_nothing(tmp_path: Path, records: RecordStore):
    transport = FakeTransport()
    ledger = SpendLedger(tmp_path / "ledger.sqlite", cap_usd=1, contingency_usd=0)

    with pytest.raises(BudgetExceeded):
        live(transport, ledger, records).batch(
            [request(p, model="claude-opus-5-6", max_tokens=60_000) for p in ["a", "b"]]
        )

    assert transport.batches == {}
