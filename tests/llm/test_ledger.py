import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fakes import FakeTransport, reply, request

from millesime.llm import LLM, BudgetExceeded, LLMRequest, RawReply, RecordStore, SpendLedger

# 40,000 output tokens of Opus are 0.8 USD: one such call fits under 1 USD, two do not.
EXPENSIVE = {"model": "claude-opus-5-6", "max_tokens": 40_000}

RESERVER = """
import sys, time
from pathlib import Path
from millesime.llm import BudgetExceeded, SpendLedger

ledger = SpendLedger(Path(sys.argv[1]), cap_usd=1, contingency_usd=0)
while not Path(sys.argv[2]).exists():
    time.sleep(0.01)
granted = 0
for _ in range(10):
    try:
        ledger.reserve("test", "claude-haiku-5-5", "call", 100_000_000)
        granted += 1
    except BudgetExceeded:
        pass
print(granted)
"""


def test_budget_blocks_before_sending(tmp_path: Path, records: RecordStore):
    transport = FakeTransport()
    ledger = SpendLedger(tmp_path / "ledger.sqlite", cap_usd=1, contingency_usd=0)
    llm = LLM(mode="live", ledger=ledger, records=records, transport=transport)

    with pytest.raises(BudgetExceeded):
        llm.call(request(model="claude-opus-5-6", max_tokens=100_000))

    assert transport.sent == []
    assert ledger.summary() == []


def test_two_parallel_calls_cannot_cross_cap(tmp_path: Path, records: RecordStore):
    both_tried = threading.Barrier(2, timeout=10)

    class SlowTransport(FakeTransport):
        def send(self, request: LLMRequest, *, timeout: float) -> RawReply:
            self.sent.append(request)
            both_tried.wait()  # holds the reservation open until the other call was refused
            return reply()

    transport = SlowTransport()
    ledger = SpendLedger(tmp_path / "ledger.sqlite", cap_usd=1, contingency_usd=0)
    llm = LLM(mode="live", ledger=ledger, records=records, transport=transport)

    def attempt(prompt: str) -> str:
        try:
            llm.call(request(prompt, **EXPENSIVE))
        except BudgetExceeded:
            both_tried.wait()
            return "refused"
        return "sent"

    with ThreadPoolExecutor(2) as pool:
        outcomes = sorted(pool.map(attempt, ["a", "b"]))

    assert outcomes == ["refused", "sent"]
    assert len(transport.sent) == 1


def test_two_processes_on_one_ledger_cannot_cross_cap(tmp_path: Path):
    path, go = tmp_path / "ledger.sqlite", tmp_path / "go"
    command = [sys.executable, "-c", RESERVER, str(path), str(go)]
    processes = [subprocess.Popen(command, stdout=subprocess.PIPE, text=True) for _ in range(3)]
    go.touch()

    granted = [int(process.communicate(timeout=60)[0]) for process in processes]

    assert sum(granted) == 10
    (line,) = SpendLedger(path).summary()
    assert line.open_nanousd == 1_000_000_000


def test_contingency_is_only_reachable_on_request(tmp_path: Path):
    ledger = SpendLedger(tmp_path / "ledger.sqlite", cap_usd=2, contingency_usd=1)

    with pytest.raises(BudgetExceeded) as error:
        ledger.reserve("test", "claude-haiku-5-5", "call", 1_500_000_000)

    assert (error.value.settled, error.value.open, error.value.requested) == (0, 0, 1_500_000_000)
    ledger.reserve("test", "claude-haiku-5-5", "call", 1_500_000_000, use_contingency=True)


def test_cap_cannot_be_raised_above_the_project_budget(tmp_path: Path):
    with pytest.raises(ValueError, match="50"):
        SpendLedger(tmp_path / "ledger.sqlite", cap_usd=51)


def test_summary_separates_settled_open_and_released(ledger: SpendLedger):
    settled = ledger.reserve("judge", "claude-haiku-5-5", "call", 500)
    released = ledger.reserve("judge", "claude-haiku-5-5", "call", 700)
    ledger.reserve("judge", "claude-haiku-5-5", "call", 900)
    ledger.settle(settled, 300)
    ledger.release(released)
    ledger.settle(settled, 999)  # a second settlement of the same reservation changes nothing

    (line,) = ledger.summary()

    assert (line.stage, line.model, line.calls) == ("judge", "claude-haiku-5-5", 2)
    assert (line.settled_nanousd, line.open_nanousd) == (300, 900)
