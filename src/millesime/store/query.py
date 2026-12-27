"""Read article versions as of a date."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import LiteralString

import psycopg
from psycopg import sql
from psycopg.rows import TupleRow, class_row

from millesime.article_text import article_text


@dataclass(frozen=True, slots=True)
class ArticleVersion:
    """A version over one period during which it applies, `valid_to` excluded."""

    cid: str
    version_id: str
    code_id: str
    num: str
    version_no: Decimal
    status: str
    section_path: str
    body_html: str
    body_text: str
    nota: str
    valid_from: date
    valid_to: date | None

    @property
    def text(self) -> str:
        """What quotes and gold spans refer to; `body_text` is only the upstream rendering."""
        return article_text(self.body_html, self.body_text)


_SELECT = sql.SQL(
    "SELECT v.cid, v.version_id, v.code_id, v.num, v.version_no, v.status, v.section_path, "
    "v.body_html, v.body_text, v.nota, lower(i.valid) AS valid_from, upper(i.valid) AS valid_to "
    "FROM version_interval i JOIN article_version v USING (cid, version_id) "
    "WHERE {condition} ORDER BY v.cid, i.valid {limit}"
)


def snapshot(on: date) -> sql.Composed:
    """The version of every article in force on `on`, as a subquery for other queries to join."""
    return sql.SQL(
        "SELECT cid, version_id, valid FROM version_interval WHERE valid @> {on}::date"
    ).format(on=sql.Literal(on))


class Store:
    def __init__(self, conn: psycopg.Connection[TupleRow]) -> None:
        self._conn = conn

    def in_force(self, cid: str, on: date) -> ArticleVersion | None:
        found = self._fetch("i.cid = %s AND i.valid @> %s::date", [cid, on])
        return found[0] if found else None

    def version(self, version_id: str) -> ArticleVersion | None:
        """The first period of a version; None if it is unknown or never applies."""
        found = self._fetch("i.version_id = %s", [version_id], limit="LIMIT 1")
        return found[0] if found else None

    def timeline(self, cid: str) -> list[ArticleVersion]:
        return self._fetch("i.cid = %s", [cid])

    def find(
        self, num: str, on: date | None = None, code_id: str | None = None
    ) -> list[ArticleVersion]:
        """Match the printed number; without `on`, every period of every matching version.

        Several codes, and several articles over time, can carry the same number.
        """
        conditions = [sql.SQL("normalise_num(v.num) = normalise_num(%s)")]
        parameters: list[str | date] = [num]
        if on is not None:
            conditions.append(sql.SQL("i.valid @> %s::date"))
            parameters.append(on)
        if code_id is not None:
            conditions.append(sql.SQL("v.code_id = %s"))
            parameters.append(code_id)
        return self._fetch(sql.SQL(" AND ").join(conditions), parameters)

    def _fetch(
        self,
        condition: LiteralString | sql.Composed,
        parameters: Sequence[str | date],
        limit: LiteralString = "",
    ) -> list[ArticleVersion]:
        query = _SELECT.format(
            condition=sql.SQL(condition) if isinstance(condition, str) else condition,
            limit=sql.SQL(limit),
        )
        with self._conn.cursor(row_factory=class_row(ArticleVersion)) as cursor:
            return cursor.execute(query, parameters).fetchall()
