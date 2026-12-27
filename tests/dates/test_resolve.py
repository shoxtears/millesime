import json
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


@pytest.mark.parametrize(
    ("question", "kind"),
    [
        ("Comparez le taux au 1er mars 2012 et au 1er mars 2040.", "future"),
        ("Comparez le taux au 1er mars 2040 et au 1er mars 2012.", "future"),
        ("Quel était le taux au 27 décembre 2026 ?", "point"),
        ("Quel sera le taux au 28 décembre 2026 ?", "future"),
        ("Comparez le taux au 1er mars 2012 et au 27 décembre 2026.", "compare"),
    ],
)
def test_one_date_past_the_horizon_makes_the_question_future(question: str, kind: str) -> None:
    result = resolve(question, date(2026, 12, 27), None)

    assert result.kind == kind
    assert len(result.dates) == (2 if question.startswith("Comparez") else 1)


@pytest.mark.parametrize("years", [("1999", "2040"), ("2040", "1999")])
def test_the_models_dates_are_held_to_the_horizon_too(years: tuple[str, str], tmp_path) -> None:
    question = (
        f"Quel régime à l'époque de ma tante, vers {years[0]}, et plus loin, vers {years[1]} ?"
    )
    mentions = [
        {"words": words, "role": "day_of_the_operation_asked_about", "counted_from": -1}
        for words in years
    ]
    reply = json.dumps({"operation": "the tax", "mentions": mentions})
    transport = ScriptedTransport({question: reply})

    result = resolve(question, date(2026, 12, 27), llm_answering(transport, tmp_path))

    assert (result.source, result.kind, len(result.dates)) == ("model", "future", 2)
