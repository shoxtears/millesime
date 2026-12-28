from datetime import date
from pathlib import Path

import pytest

from millesime.agent.outcome import Outcome
from millesime.api.shipped import Choice, Shipped
from millesime.config import Settings
from millesime.dates.models import AsOf
from millesime.demo import record as demo_record
from millesime.demo.questions import Asked, expand, load_questions
from millesime.demo.recordings import load_recordings

DEMO = Path(__file__).parents[2] / "demo"
TODAY = date(2026, 8, 5)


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
