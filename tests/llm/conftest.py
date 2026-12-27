from pathlib import Path

import pytest

from millesime.llm import RecordStore, SpendLedger


@pytest.fixture
def records(tmp_path: Path) -> RecordStore:
    return RecordStore(tmp_path / "records.sqlite", tmp_path / "recordings")


@pytest.fixture
def ledger(tmp_path: Path) -> SpendLedger:
    return SpendLedger(tmp_path / "ledger.sqlite")
