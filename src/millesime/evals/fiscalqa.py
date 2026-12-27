"""The public FiscalQA Pro scorer and the released responses.

`score_fiscalqa` is a typed port of `scripts/score_nuggets.py` from
https://github.com/rosecymbler/fiscal-fr-bench at commit
6ca3807d46926f6f5b355d2d435b4baa05300bdf (MIT licence). The matching rules are upstream's,
kept unchanged so that our numbers compare with the published ones.
"""

import ast
import re
import unicodedata
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, JsonValue, TypeAdapter, field_validator

from millesime.config import Settings

_BENCHMARK = "data/benchmark"
_CANARY = "_CANARY_"
# The released files call both oracle and production retrieval "C"; the folder tells them apart.
_RELEASES: Mapping[str, Mapping[str, str]] = {
    "condA_merged_209": {"A": "A"},
    "condBC_2026-08-05": {"B": "B", "C": "C-oracle"},
    "condCprod_2026-08-05": {"C": "C-prod"},
}
_NUMBER = re.compile(r"\d+(?:\.\d+)?")


class FiscalResponse(BaseModel, frozen=True):
    qid: str
    model: str
    condition: str
    response_text: str
    gold_version_id: str | None = None
    retrieved_version_ids: tuple[str, ...] | None = None

    @field_validator("retrieved_version_ids", mode="before")
    @classmethod
    def _parse_python_list(cls, value: object) -> object:
        return ast.literal_eval(value) if isinstance(value, str) else value


class Nugget(BaseModel, frozen=True):
    nugget_id: str
    kind: Literal["regex", "exact", "numeric_tol", "provenance"]
    pattern: str = ""
    value: str = ""
    target: float | None = None
    tol: float = 0.01
    required: bool = True


class QuestionHits(BaseModel, frozen=True):
    model: str
    condition: str
    qid: str
    strict: bool
    coverage: float
    hits: dict[str, bool]


class GroupScore(BaseModel, frozen=True):
    """`strict` and `coverage` are shares between 0 and 1."""

    model: str
    condition: str
    n: int
    strict: float
    coverage: float


class ScoreReport(BaseModel, frozen=True):
    groups: tuple[GroupScore, ...]
    questions: tuple[QuestionHits, ...]

    def pooled(self, condition: str) -> GroupScore:
        """All models of one condition together, each response counted once."""
        return _group("pooled", condition, [q for q in self.questions if q.condition == condition])


class Recall(BaseModel, frozen=True):
    hits: int
    n: int


def load_nuggets(data_dir: Path) -> dict[str, tuple[Nugget, ...]]:
    records = TypeAdapter(list[dict[str, JsonValue]]).validate_json(
        (data_dir / _BENCHMARK / "nuggets.json").read_bytes()
    )
    nuggets: defaultdict[str, list[Nugget]] = defaultdict(list)
    for record in records:
        if (qid := record["qid"]) != _CANARY:
            nuggets[str(qid)].append(Nugget.model_validate(record))
    return {qid: tuple(items) for qid, items in nuggets.items()}


def load_released(data_dir: Path) -> list[FiscalResponse]:
    """Every released response, with conditions A, B, C-oracle, C-prod and short model names."""
    adapter = TypeAdapter(list[FiscalResponse])
    responses: list[FiscalResponse] = []
    for folder, conditions in _RELEASES.items():
        for path in sorted((data_dir / _BENCHMARK / folder).glob("*.json")):
            responses += [
                response.model_copy(
                    update={
                        "model": response.model.rsplit("/", 1)[-1],
                        "condition": conditions[response.condition],
                    }
                )
                for response in adapter.validate_json(path.read_bytes())
            ]
    return responses


def score_fiscalqa(
    responses: Sequence[FiscalResponse],
    *,
    nuggets: Mapping[str, Sequence[Nugget]] | None = None,
) -> ScoreReport:
    """Score each response against its question's rubric.

    Unlike upstream, a response whose question has no rubric raises instead of being dropped:
    a mistyped id must not shrink the denominator.
    """
    if nuggets is None:
        nuggets = load_nuggets(Settings.load().data_dir)
    questions = tuple(_score(response, nuggets.get(response.qid, ())) for response in responses)
    grouped: defaultdict[tuple[str, str], list[QuestionHits]] = defaultdict(list)
    for question in questions:
        grouped[question.model, question.condition].append(question)
    groups = tuple(_group(*key, grouped[key]) for key in sorted(grouped))
    return ScoreReport(groups=groups, questions=questions)


def retrieved_recall(
    responses: Sequence[FiscalResponse], k: int = 5
) -> dict[tuple[str, str], Recall]:
    """Per (model, condition): responses whose gold version is among the first k retrieved."""
    found: defaultdict[tuple[str, str], list[bool]] = defaultdict(list)
    for response in responses:
        found[response.model, response.condition].append(
            response.gold_version_id in (response.retrieved_version_ids or ())[:k]
        )
    return {key: Recall(hits=sum(hits), n=len(hits)) for key, hits in found.items()}


def _score(response: FiscalResponse, rubric: Sequence[Nugget]) -> QuestionHits:
    # Version provenance is measured by retrieved_recall, not against the response text.
    scored = [nugget for nugget in rubric if nugget.kind != "provenance"]
    if not scored:
        raise ValueError(f"no rubric for question {response.qid!r}")
    text = _normalize(response.response_text)
    numbers = [float(number) for number in _NUMBER.findall(text)]
    hits = [_matches(nugget, text, numbers) for nugget in scored]
    required = [hit for hit, nugget in zip(hits, scored, strict=True) if nugget.required]
    return QuestionHits(
        model=response.model,
        condition=response.condition,
        qid=response.qid,
        strict=all(required or hits),
        coverage=sum(hits) / len(hits),
        hits={nugget.nugget_id: hit for nugget, hit in zip(scored, hits, strict=True)},
    )


def _normalize(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).lower()
    normalized = re.sub(
        r"(\d+)\s*(?:1/3|⅓)", lambda m: f"{int(m.group(1)) + 1 / 3:.4f}", normalized
    )
    normalized = re.sub(r"(?<=\d)[\s\u00a0\u202f.](?=\d{3}\b)", "", normalized)
    return re.sub(r"(?<=\d),(?=\d)", ".", normalized)


def _matches(nugget: Nugget, text: str, numbers: Sequence[float]) -> bool:
    match nugget.kind:
        case "regex":
            return re.search(nugget.pattern, text, re.IGNORECASE) is not None
        case "exact":
            return _normalize(nugget.value) in text
        case "numeric_tol" if nugget.target is not None:
            return any(abs(number - nugget.target) <= nugget.tol for number in numbers)
        case _:
            raise ValueError(f"nugget {nugget.nugget_id!r} cannot be matched against text")


def _group(model: str, condition: str, questions: Sequence[QuestionHits]) -> GroupScore:
    if not questions:
        raise ValueError(f"no responses for {model} {condition}")
    return GroupScore(
        model=model,
        condition=condition,
        n=len(questions),
        strict=sum(q.strict for q in questions) / len(questions),
        coverage=sum(q.coverage for q in questions) / len(questions),
    )
