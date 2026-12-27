"""The store, read from the corpus file: re-scoring must run without a database or a model."""

from datetime import date
from functools import cached_property
from pathlib import Path
from typing import Protocol

from millesime.data.corpus import RawVersion, load_versions
from millesime.store.intervals import Interval, resolve_intervals
from millesime.store.query import ArticleVersion


class Corpus(Protocol):
    """What scoring and the safety layer read of the store."""

    def version(self, version_id: str) -> ArticleVersion | None: ...

    def in_force(self, cid: str, on: date) -> ArticleVersion | None: ...

    def timeline(self, cid: str) -> list[ArticleVersion]: ...


class CorpusStore:
    """Reads the file on first use, so a report without system runs never touches it."""

    def __init__(self, data_dir: Path) -> None:
        self._data_dir = data_dir

    def version(self, version_id: str) -> ArticleVersion | None:
        periods = self._by_version.get(version_id)
        return self._build(periods[0]) if periods else None

    def in_force(self, cid: str, on: date) -> ArticleVersion | None:
        for period in self._by_article.get(cid, []):
            if period.valid_from <= on and (period.valid_to is None or on < period.valid_to):
                return self._build(period)
        return None

    def timeline(self, cid: str) -> list[ArticleVersion]:
        return [self._build(period) for period in self._by_article.get(cid, [])]

    @cached_property
    def _rows(self) -> dict[tuple[str, str], RawVersion]:
        return {(row.cid, row.version_id): row for row in self._loaded}

    @cached_property
    def _loaded(self) -> list[RawVersion]:
        return load_versions(self._data_dir)

    @cached_property
    def _intervals(self) -> list[Interval]:
        return resolve_intervals(self._loaded)

    @cached_property
    def _by_version(self) -> dict[str, list[Interval]]:
        found: dict[str, list[Interval]] = {}
        for period in self._intervals:
            found.setdefault(period.version_id, []).append(period)
        return found

    @cached_property
    def _by_article(self) -> dict[str, list[Interval]]:
        found: dict[str, list[Interval]] = {}
        for period in self._intervals:
            found.setdefault(period.cid, []).append(period)
        return found

    def _build(self, period: Interval) -> ArticleVersion:
        row = self._rows[period.cid, period.version_id]
        return ArticleVersion(
            cid=row.cid,
            version_id=row.version_id,
            code_id=row.code_id,
            num=row.num,
            version_no=row.version_no,
            status=row.status,
            section_path=row.section_path,
            body_html=row.html,
            body_text=row.text,
            nota=row.nota,
            valid_from=period.valid_from,
            valid_to=period.valid_to,
        )
