import re
import threading
from datetime import date
from pathlib import Path

import pytest

from millesime.agent.outcome import Outcome
from millesime.answer.standing import Stand
from millesime.api.recorded import RecordedBackend
from millesime.api.settings import ApiSettings
from millesime.api.shipped import Choice, Shipped, load_shipped
from millesime.config import Settings
from millesime.dates.models import AsOf
from millesime.demo import record as demo_record
from millesime.demo.questions import Asked, expand, load_questions
from millesime.demo.recordings import load_recordings
from millesime.store.query import Store

DEMO = Path(__file__).parents[2] / "demo"
TODAY = date(2026, 8, 5)

# What each claim of the current text comes to on the date asked, written after reading the
# article in force that day.
STANDING: dict[str, list[tuple[str, str, list[str]]]] = {
    "farm-deficits@2000-12-31": [("127 677", "€", ["not_stated"])],  # 350 000 F
    "farm-deficits@2009-01-01": [("127 677", "€", ["not_stated"])],  # 101 300 euros
    "farm-deficits@2024-08-08": [("127 677", "€", ["not_stated"])],  # 125 419 €
    "corporate-tax-rate@2016-03-01": [("25", "%", ["stated"])],  # a reduced rate
    "corporate-tax-rate@2020-03-01": [("19", "%", ["stated"])],  # the rate on long-term gains
    "corporate-tax-rate@2023-03-01": [("25", "%", ["stated"])],
    "reduced-vat@2013-03-01": [("5,5", "%", ["stated"])],
    "reduced-vat@2015-03-01": [("5,5", "%", ["stated"])],
    "reduced-vat@2024-03-01": [("5,5", "%", ["stated"])],
    "inheritance-allowance@2010-09-01": [("100 000", "€", ["not_stated"])],  # 156 974 €
    "inheritance-allowance@2024-03-01": [("100 000", "€", ["stated"])],
    "micro-business@2012-03-01": [("188 700", "€", ["not_stated"])],  # 81 500 €
    "micro-business@2019-03-01": [("188 700", "€", ["not_stated"])],  # 170 000 €
    "micro-business@2024-03-01": [("188 700", "€", ["stated"])],
    "work-expenses-cap@2019-08-01": [("14 426", "€", ["not_stated"])],  # 12 502 €
    "work-expenses-cap@2024-09-01": [("14 426", "€", ["not_stated"])],  # 14 171 €
    "corporate-donations@2005-03-01": [("60", "%", ["stated"]), ("40", "%", ["not_stated"])],
    "corporate-donations@2021-03-01": [("60", "%", ["stated"]), ("40", "%", ["stated"])],
    # 30 p. 100 of salaries; the only 5 is the footnote mark "(5)".
    "research-credit@1997-03-01": [("30", "%", ["stated"]), ("5", "%", ["not_stated"])],
    "research-credit@2010-03-01": [("30", "%", ["stated"]), ("5", "%", ["stated"])],
    "high-income-contribution@2019-03-01": [("3", "%", ["stated"]), ("4", "%", ["stated"])],
}


def _written(value: str, text: str) -> bool:
    """Whether the digits of `value` stand as a whole number, whatever spaces part them."""
    digits = r"\s*".join(c for c in value if not c.isspace())
    return re.search(rf"(?<!\d){digits}(?!\d)", text) is not None


def test_every_demo_question_has_a_recording():
    """Every question states its dates, so no database is read to expand them."""
    asked = expand(load_questions(DEMO / "questions.json"), None, TODAY)  # pyright: ignore[reportArgumentType]
    recorded = {entry.id for entry in load_recordings(DEMO / "recorded.json").entries}

    assert [a.id for a in asked if a.id not in recorded] == []


def test_an_interrupted_recording_leaves_the_whole_file(tmp_path, monkeypatch):
    class Stops:
        def __init__(self, *args, **kwargs):
            pass

        def run(self, question, *, sample=0):
            if question == "second":
                raise KeyboardInterrupt
            missing = AsOf(kind="missing", dates=(), evidence=(), confidence=0.0, source="parser")
            return Outcome(
                question=question,
                as_of=missing,
                answer=None,
                violations=(),
                hits=(),
                steps=(),
                cost_nanousd=0,
                latency_ms=0,
                stopped_by=None,
            )

    monkeypatch.setattr(demo_record, "single_pass", Stops)
    monkeypatch.setattr(demo_record, "CurrentText", Stops)
    out = tmp_path / "recorded.json"
    out.write_text("whole")
    asked = [Asked(id=name, on=TODAY, question=name) for name in ("first", "second")]
    shipped = Shipped(Choice(retriever="bm25"), False, None)

    with pytest.raises(KeyboardInterrupt):
        demo_record.record(asked, shipped, None, None, None, Settings(today=TODAY), out)  # pyright: ignore[reportArgumentType]

    assert out.read_text() == "whole"
    kept = load_recordings(tmp_path / "recorded.json.part")
    assert [entry.id for entry in kept.entries] == ["first"]


@pytest.mark.db
@pytest.mark.corpus
def test_the_recorded_current_text_answers_are_judged_against_the_law(ingested, test_database):
    store = Store(ingested.connection)
    recordings = load_recordings(DEMO / "recorded.json")
    backend = RecordedBackend(test_database, recordings, load_shipped(ApiSettings().reports))

    found = {}
    for entry in recordings.entries:
        answered = backend.current_text(entry.question, entry.today, cancelled=threading.Event())
        assert answered.recorded, entry.id
        if answered.claims:
            found[entry.id] = [
                (c.value.replace("\u00a0", " "), c.unit, [s.result.value for s in c.standing])
                for c in answered.claims
            ]
        for claim in answered.claims:
            for seen in claim.standing:
                if seen.result is Stand.NOT_STATED:
                    assert seen.version_id is not None
                    version = store.version(seen.version_id)
                    assert version is not None
                    text = re.sub(r"\(\d{1,2}\)", "", f"{version.text} {version.nota}")
                    assert not _written(claim.value, text), entry.id

    assert found == STANDING
