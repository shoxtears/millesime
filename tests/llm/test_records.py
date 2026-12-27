from pathlib import Path

from fakes import FakeTransport, request

from millesime.llm import LLM, RecordStore, SpendLedger


def test_exported_pack_is_deterministic_and_replays_on_its_own(
    tmp_path: Path, ledger: SpendLedger, records: RecordStore
):
    requests = [request("a"), request("b")]
    live = LLM(mode="live", ledger=ledger, records=records, transport=FakeTransport())
    live.map(requests)
    keys = [r.key() for r in requests]

    first = records.export_pack("first", keys).read_bytes()
    second = records.export_pack("second", list(reversed(keys))).read_bytes()

    assert first == second
    fresh = RecordStore(tmp_path / "empty.sqlite", tmp_path / "recordings")
    replay = LLM(mode="replay", ledger=None, records=fresh)
    assert replay.call(requests[1]).text == "réponse: b"
