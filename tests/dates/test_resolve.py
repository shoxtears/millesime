from datetime import date
from pathlib import Path

import pytest
from cases import (
    CONTEXT_CASES,
    PARSER_CASES,
    REVIEW_CASES,
    TODAY,
    UNLABELLED,
    Case,
)
from scripted import ScriptedTransport, llm_answering

from millesime.dates import AsOf, DateUnreadable, resolve


def outcome(result: AsOf) -> tuple[str, tuple[str, ...]]:
    return result.kind, tuple(d.isoformat() for d in result.dates)


@pytest.mark.parametrize(
    "case", PARSER_CASES + REVIEW_CASES + CONTEXT_CASES, ids=lambda case: case.question[:60]
)
def test_parser_settles_case_without_asking_the_model(case: Case, tmp_path: Path) -> None:
    transport = ScriptedTransport({})

    result = resolve(case.question, TODAY, llm_answering(transport, tmp_path))

    assert outcome(result) == (case.kind, case.dates)
    assert result.evidence == case.evidence
    assert result.source == "parser"
    assert transport.sent == []


@pytest.mark.parametrize("question", UNLABELLED, ids=lambda question: question[:60])
def test_parser_does_not_settle_a_debatable_question(question: str) -> None:
    result = resolve(question, TODAY)

    assert result.kind == "missing" or result.confidence < 0.4


def test_today_is_the_parameter() -> None:
    question = "Quel taux au 1er janvier 2017 ?"

    assert resolve(question, date(2016, 1, 1)).kind == "future"
    assert resolve(question, date(2018, 1, 1)).kind == "point"
    assert resolve("Quel taux aujourd'hui ?", date(2001, 2, 3)).dates == (date(2001, 2, 3),)


def test_confidence_falls_with_precision() -> None:
    exact, month, year = (
        resolve(f"Quel taux {words} ?", TODAY).confidence
        for words in ("au 1er mars 2015", "en mars 2015", "en 2015")
    )

    assert exact > month > year > 0


UNSETTLED = "Quel était le taux de la TVA à l'époque de ma grand-mère ?"


@pytest.mark.parametrize(
    "reply",
    [
        "pas du JSON",
        '{"operation": "x"}',
    ],
)
def test_an_unreadable_date_reply_is_asked_again_then_fails(reply: str, tmp_path: Path) -> None:
    transport = ScriptedTransport({UNSETTLED: reply})

    with pytest.raises(DateUnreadable):
        resolve(UNSETTLED, TODAY, llm_answering(transport, tmp_path))

    assert [request.sample for request in transport.sent] == [0, 100]


@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens"])
def test_a_refused_or_cut_off_date_reply_fails(stop_reason: str, tmp_path: Path) -> None:
    transport = ScriptedTransport({UNSETTLED: ""}, stop_reason=stop_reason)

    with pytest.raises(DateUnreadable):
        resolve(UNSETTLED, TODAY, llm_answering(transport, tmp_path))

    assert len(transport.sent) == 1
