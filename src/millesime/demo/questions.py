"""`demo/questions.json`: the questions of the demo, written once for several dates.

    {"questions": [{"id": "a-name", "question": "... au {date} ... ?",
                    "english": "... ?",
                    "article": {"number": "156", "code": "CGI"},
                    "dates": ["2009-01-01", "2014-05-30"]}]}

`english` says what the question asks, without its date; the page shows it under the French.
An optional `note`, in English, is one line about which date to ask; the page shows it too.
`{date}` is replaced by the French form of each date. Without `dates`, the question is asked
on every date on which the cited article changes, which for some articles is dozens.
"""

from collections.abc import Sequence
from datetime import date
from pathlib import Path

from pydantic import BaseModel, Field, field_validator

from millesime.data.corpus import CODE_NAMES
from millesime.store.query import Store

QUESTIONS_FILE = Path("demo/questions.json")
_CODE_IDS = {name: code_id for code_id, name in CODE_NAMES.items()}
_MONTHS = (
    "janvier",
    "février",
    "mars",
    "avril",
    "mai",
    "juin",
    "juillet",
    "août",
    "septembre",
    "octobre",
    "novembre",
    "décembre",
)


class Cited(BaseModel, frozen=True):
    number: str
    code: str

    @field_validator("code")
    @classmethod
    def _known(cls, code: str) -> str:
        if code not in _CODE_IDS:
            raise ValueError(f"unknown code {code!r}; known: {', '.join(_CODE_IDS)}")
        return code


class DemoQuestion(BaseModel, frozen=True):
    id: str
    question: str
    english: str
    article: Cited
    dates: tuple[date, ...] = Field(default=())
    note: str = ""

    @field_validator("question")
    @classmethod
    def _has_a_date(cls, question: str) -> str:
        if "{date}" not in question:
            raise ValueError("a demo question holds {date}")
        return question


class _File(BaseModel):
    questions: tuple[DemoQuestion, ...]


class Asked(BaseModel, frozen=True):
    """One question on one date."""

    id: str
    on: date
    question: str


def load_questions(path: Path = QUESTIONS_FILE) -> tuple[DemoQuestion, ...]:
    return _File.model_validate_json(path.read_bytes()).questions


def expand(questions: Sequence[DemoQuestion], store: Store, today: date) -> list[Asked]:
    asked: list[Asked] = []
    for item in questions:
        for on in item.dates or _changes(item.article, store, today):
            text = item.question.replace("{date}", _french(on))
            asked.append(Asked(id=f"{item.id}@{on.isoformat()}", on=on, question=text))
    return asked


def _changes(article: Cited, store: Store, today: date) -> list[date]:
    versions = store.find(article.number, code_id=_CODE_IDS[article.code])
    if not versions:
        raise ValueError(f"the corpus has no article {article.number} of {article.code}")
    return sorted({v.valid_from for v in versions if v.valid_from <= today})


def _french(day: date) -> str:
    number = "1er" if day.day == 1 else str(day.day)
    return f"{number} {_MONTHS[day.month - 1]} {day.year}"
