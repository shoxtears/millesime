"""A chunk as part of one version of one article, and where the builder reads them from."""

from dataclasses import dataclass
from datetime import date

import psycopg
from psycopg.rows import TupleRow, class_row

from millesime.bench.eligibility import FREEZE


@dataclass(frozen=True, slots=True)
class Passage:
    hash: str
    cid: str
    version_id: str
    code_id: str
    num: str
    section_path: str
    prefix: str
    body: str
    valid_from: date
    valid_to: date | None
    """The first day the version no longer applies; None while it does."""

    @property
    def content(self) -> str:
        """What the index embeds."""
        return f"{self.prefix}\n{self.body}"

    def in_force(self, on: date) -> bool:
        return self.valid_from <= on and (self.valid_to is None or on < self.valid_to)


def stored_passages(conn: psycopg.Connection[TupleRow]) -> list[Passage]:
    """Every chunk of every version that applies on some day up to the date of the corpus."""
    with conn.cursor(row_factory=class_row(Passage)) as cursor:
        return cursor.execute(
            "SELECT encode(c.hash, 'hex') AS hash, i.cid, i.version_id, v.code_id, v.num, "
            "v.section_path, c.prefix, c.body, "
            "lower(i.valid) AS valid_from, upper(i.valid) AS valid_to "
            "FROM version_interval i JOIN article_version v ON v.version_id = i.version_id "
            "JOIN chunk_version cv ON cv.version_id = i.version_id "
            "JOIN chunk c ON c.hash = cv.hash WHERE lower(i.valid) <= %s",
            [FREEZE],
        ).fetchall()
