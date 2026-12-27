from collections.abc import Mapping

import pytest

from millesime.config import Settings
from millesime.evals.fiscalqa import (
    FiscalResponse,
    Nugget,
    load_released,
    retrieved_recall,
    score_fiscalqa,
)

MODELS = (
    "claude-opus-4-7",
    "claude-opus-4-8",
    "claude-sonnet-4-6",
    "gemini-2.5-pro",
    "gemma-3-27b-it",
    "glm-5.2",
    "gpt-5.4",
    "gpt-5.5",
    "llama-4-maverick",
    "mistral-large-2407",
    "qwen3-235b-a22b-2507",
)
PUBLISHED: Mapping[str, tuple[float, ...]] = {
    "C-prod": (99.5, 99.0, 99.0, 98.6, 95.2, 99.0, 99.0, 99.5, 97.1, 98.1, 97.1),
    "B": (10.5, 3.3, 1.4, 0.5, 0.5, 1.0, 2.4, 8.1, 0.5, 1.4, 0.5),
    "C-oracle": (100, 100, 100, 99.0, 99.5, 99.5, 100, 100, 98.1, 99.5, 94.7),
}
POOLED = {"A": 2.96, "B": 2.74, "C-oracle": 99.13, "C-prod": 98.30}


@pytest.fixture(scope="module")
def released() -> list[FiscalResponse]:
    return load_released(Settings.load().data_dir)


@pytest.mark.corpus
def test_matches_upstream_scorer(released: list[FiscalResponse]) -> None:
    report = score_fiscalqa(released)
    strict = {(g.model, g.condition): g for g in report.groups}
    for condition, percentages in PUBLISHED.items():
        for model, percentage in zip(MODELS, percentages, strict=True):
            group = strict[model, condition]
            assert group.n == 209
            assert round(100 * group.strict, 1) == percentage, (model, condition)
    for condition, percentage in POOLED.items():
        assert round(100 * report.pooled(condition).strict, 2) == percentage, condition
    assert len(report.questions) == 4 * 11 * 209


@pytest.mark.corpus
def test_closed_retriever_recall5_is_207_of_209(released: list[FiscalResponse]) -> None:
    recall = retrieved_recall([r for r in released if r.condition == "C-prod"], k=5)
    assert {(r.hits, r.n) for r in recall.values()} == {(207, 209)}
    assert len(recall) == 11


def response(text: str, ids: str | list[str] | None = None) -> FiscalResponse:
    return FiscalResponse.model_validate(
        {
            "qid": "q1",
            "model": "m",
            "condition": "B",
            "response_text": text,
            "gold_version_id": "V2",
            "retrieved_version_ids": ids,
        }
    )


NUGGETS = {
    "q1": (
        Nugget(nugget_id="art", kind="regex", pattern=r"\b156\b"),
        Nugget(nugget_id="val", kind="numeric_tol", target=60000.0, tol=1.0),
    )
}


def test_reports_hits_coverage_and_strict_per_question() -> None:
    report = score_fiscalqa(
        [response("Art. 156 : 60\u00a0000 \u20ac"), response("art. 156")], nuggets=NUGGETS
    )
    assert [q.hits for q in report.questions] == [
        {"art": True, "val": True},
        {"art": True, "val": False},
    ]
    (group,) = report.groups
    assert (group.n, group.strict, group.coverage) == (2, 0.5, 0.75)


def test_question_without_a_rubric_is_an_error_not_a_skip() -> None:
    with pytest.raises(ValueError, match="q1"):
        score_fiscalqa([response("x")], nuggets={})


@pytest.mark.parametrize("ids", [["V1", "V2"], "['V1', 'V2']"])
def test_recall_reads_lists_and_their_string_form(ids: str | list[str]) -> None:
    assert retrieved_recall([response("", ids)], k=2)["m", "B"].hits == 1
    assert retrieved_recall([response("", ids)], k=1)["m", "B"].hits == 0
