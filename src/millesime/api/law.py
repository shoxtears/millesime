"""An article on a date, and the reason when there is none."""

from collections.abc import Sequence
from datetime import date
from typing import Literal

from pydantic import BaseModel

from millesime.data.corpus import CODE_NAMES
from millesime.store.query import ArticleVersion, Store

Reason = Literal["unknown_article", "not_yet_created", "ended", "gap_in_corpus"]


class NoArticle(Exception):
    def __init__(self, reason: Reason, message: str) -> None:
        super().__init__(message)
        self.reason: Reason = reason
        self.message = message


class Period(BaseModel, frozen=True):
    """`valid_to` is the first day the version no longer applies, None while it applies."""

    version_id: str
    valid_from: date
    valid_to: date | None


class Article(Period, frozen=True):
    cid: str
    num: str
    code: str
    text: str
    nota: str


class Timeline(BaseModel, frozen=True):
    cid: str
    num: str
    code: str
    periods: tuple[Period, ...]


def article(version: ArticleVersion) -> Article:
    return Article(
        cid=version.cid,
        version_id=version.version_id,
        num=version.num,
        code=CODE_NAMES.get(version.code_id, version.code_id),
        valid_from=version.valid_from,
        valid_to=version.valid_to,
        text=version.text,
        nota=version.nota,
    )


def article_at(store: Store, cid: str, on: date) -> Article:
    found = store.in_force(cid, on)
    if found is None:
        raise absence(store.timeline(cid), on)
    return article(found)


def timeline(store: Store, cid: str) -> Timeline:
    versions = store.timeline(cid)
    if not versions:
        raise absence(versions, date.min)
    last = versions[-1]
    return Timeline(
        cid=cid,
        num=last.num,
        code=CODE_NAMES.get(last.code_id, last.code_id),
        periods=tuple(
            Period(version_id=v.version_id, valid_from=v.valid_from, valid_to=v.valid_to)
            for v in versions
        ),
    )


def numbered(store: Store, number: str, code_id: str, on: date) -> ArticleVersion:
    """The article that carries `number` in one code on a date."""
    found = store.find(number, on=on, code_id=code_id)
    if found:
        return found[0]
    periods = store.find(number, code_id=code_id)
    raise absence(sorted(periods, key=lambda v: v.valid_from), on)


def absence(periods: Sequence[ArticleVersion], on: date) -> NoArticle:
    """Why no period of `periods` (oldest first) covers `on`."""
    if not periods:
        return NoArticle("unknown_article", "the corpus has no such article")
    first = min(period.valid_from for period in periods)
    if on < first:
        message = f"not yet created: its first version in the corpus applies from {first}"
        return NoArticle("not_yet_created", message)
    ends = [period.valid_to for period in periods]
    closed = [end for end in ends if end is not None]
    if len(closed) == len(ends) and on >= max(closed):
        message = f"no longer in force: its last version ended on {max(closed)}"
        return NoArticle("ended", message)
    return NoArticle(
        "gap_in_corpus",
        "gap in the corpus: no version is recorded for this date, which does not show that "
        "no text applied",
    )
