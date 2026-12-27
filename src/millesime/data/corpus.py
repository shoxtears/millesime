"""Typed loading of the upstream corpus and of the scored questions."""

import html
import json
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

import polars as pl
from pydantic import BaseModel, Field, JsonValue, TypeAdapter

CODE_NAMES: dict[str, str] = {
    "LEGITEXT000006069577": "CGI",
    "LEGITEXT000006069583": "LPF",
    "LEGITEXT000006069568": "CGI annexe I",
    "LEGITEXT000006069569": "CGI annexe II",
    "LEGITEXT000006069574": "CGI annexe III",
    "LEGITEXT000006069576": "CGI annexe IV",
}

CORPUS_PATH = "data/articles_cgi_versioned.parquet"
QUESTIONS_PATH = "data/benchmark/questions.json"

_CANARY = "_CANARY_"


@dataclass(frozen=True, slots=True)
class RawVersion:
    """One version of one article, as published upstream."""

    version_id: str
    cid: str
    num: str
    status: str
    html: str
    text: str
    nota: str
    start: date
    end: date
    version_no: Decimal
    code_id: str
    section_path: str


@dataclass(frozen=True, slots=True)
class FiscalQuestion:
    qid: str
    prompt: str
    date_anchor: date
    code: str
    article_cid: str
    version_id: str
    canonical_answer: str


class _VersionRow(BaseModel):
    id: str
    cid: str
    num: str | None
    etat: str
    texte_html: str | None
    texte_clean: str | None
    nota: str | None
    date_debut: datetime
    date_fin: datetime
    version: Decimal
    code_id: str
    metadata: str | None


class _Metadata(BaseModel):
    section_path: str | None = Field(default=None, alias="fullSectionsTitre")


class _Gold(BaseModel):
    code: str
    article_cid: str
    version_id: str
    canonical_answer: str


class _QuestionRow(BaseModel):
    qid: str
    prompt: str
    date_anchor: date
    gold: _Gold


def load_versions(data_dir: Path) -> list[RawVersion]:
    frame = pl.read_parquet(data_dir / CORPUS_PATH, columns=list(_VersionRow.model_fields))
    return [_version(_VersionRow.model_validate(row)) for row in frame.iter_rows(named=True)]


def _version(row: _VersionRow) -> RawVersion:
    metadata = _Metadata.model_validate(json.loads(row.metadata or "{}"))
    return RawVersion(
        version_id=row.id,
        cid=row.cid,
        num=row.num or "",
        status=row.etat,
        html=row.texte_html or "",
        text=row.texte_clean or "",
        nota=row.nota or "",
        start=row.date_debut.date(),
        end=row.date_fin.date(),
        version_no=row.version,
        code_id=row.code_id,
        section_path=html.unescape(metadata.section_path or ""),
    )


def load_questions(data_dir: Path) -> list[FiscalQuestion]:
    """The scored set: temporal questions (regime R3) that upstream marks as in scope."""
    records = TypeAdapter(list[dict[str, JsonValue]]).validate_json(
        (data_dir / QUESTIONS_PATH).read_bytes()
    )
    return [
        _question(_QuestionRow.model_validate(record))
        for record in records
        if record.get("qid") != _CANARY
        and record.get("regime") == "R3"
        and record.get("scope") == "in"
    ]


def _question(row: _QuestionRow) -> FiscalQuestion:
    return FiscalQuestion(
        qid=row.qid,
        prompt=row.prompt,
        date_anchor=row.date_anchor,
        code=row.gold.code,
        article_cid=row.gold.article_cid,
        version_id=row.gold.version_id,
        canonical_answer=row.gold.canonical_answer,
    )
