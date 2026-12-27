import json
from datetime import date
from pathlib import Path

import pytest
from cases import (
    CASES,
    CONTEXT_CASES,
    MODEL_CASES,
    PARSER_CASES,
    REVIEW_CASES,
    TODAY,
    Case,
)
from scripted import ScriptedTransport, llm_answering

from millesime.dates import AsOf, resolve


def _outcome(result: AsOf) -> tuple[str, tuple[str, ...]]:
    return result.kind, tuple(d.isoformat() for d in result.dates)


@pytest.mark.parametrize(
    "case", PARSER_CASES + REVIEW_CASES + CONTEXT_CASES, ids=lambda case: case.question[:60]
)
def test_parser_settles_case_without_asking_the_model(case: Case, tmp_path: Path) -> None:
    transport = ScriptedTransport({})
    llm = llm_answering(transport, tmp_path) if case.kind != "missing" else None

    result = resolve(case.question, TODAY, llm)

    assert _outcome(result) == (case.kind, case.dates)
    assert result.evidence == case.evidence
    assert result.source == "parser"
    assert transport.sent == []


@pytest.mark.parametrize("case", MODEL_CASES, ids=lambda case: case.question[:60])
def test_model_case(case: Case, tmp_path: Path) -> None:
    transport = ScriptedTransport({case.question: json.dumps(case.model)})

    result = resolve(case.question, TODAY, llm_answering(transport, tmp_path))

    assert _outcome(result) == (case.kind, case.dates)
    assert result.evidence == case.evidence
    assert result.source == "model"
    [request] = transport.sent
    assert (request.model, request.effort, request.stage) == ("claude-haiku-5-5", "low", "dates")
    assert request.json_schema is not None


def test_case_set_is_large_enough() -> None:
    assert len(CASES) >= 60
    assert len(MODEL_CASES) >= 12


def test_parser_alone_never_invents_a_date_on_model_cases() -> None:
    for case in MODEL_CASES:
        result = resolve(case.question, TODAY)
        assert result.source == "parser"
        assert result.kind == "missing" or result.confidence <= 0.5, case.question


@pytest.mark.parametrize(
    "reply",
    [
        "pas du JSON",
        '{"kind": "point", "dates": []}',
        '{"kind": "point", "dates": [{"date": "2013-02-30", "words": "l\'an dernier"}]}',
        '{"kind": "compare", "dates": [{"date": "2025-01-01", "words": "l\'an dernier"}]}',
    ],
    ids=["not-json", "no-date", "impossible-date", "compare-with-one"],
)
def test_unusable_reply_gives_missing(reply: str, tmp_path: Path) -> None:
    question = "Quel était le taux l'an dernier ?"
    llm = llm_answering(ScriptedTransport({question: reply}), tmp_path)

    result = resolve(question, TODAY, llm)

    assert (result.kind, result.dates, result.source) == ("missing", (), "model")


def test_truncated_reply_gives_missing(tmp_path: Path) -> None:
    question = "Quel était le taux l'an dernier ?"
    reply = '{"kind": "point", "dates": [{"date": "2025-01-01", "words": "l\'an dernier"}]}'
    llm = llm_answering(ScriptedTransport({question: reply}, stop_reason="max_tokens"), tmp_path)

    assert resolve(question, TODAY, llm).kind == "missing"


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
