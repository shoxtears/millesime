"""Fetch an article by its printed number, in the version in force on a date."""

import hashlib
import re
from collections.abc import Sequence
from datetime import date

from millesime.agent.common import Articles
from millesime.article_text import article_lines
from millesime.data.corpus import CODE_NAMES
from millesime.retrieval.hits import DateRange, Hit
from millesime.store.query import ArticleVersion

# A looked-up article has no chunk to stand for it, and some run to tens of pages.
_MAX_CHARS = 6_000
# Several codes can carry one number.
_MAX_VERSIONS = 3
_CODE_ORDER = list(CODE_NAMES)
_PREFIX = re.compile(r"^\s*(?:l['\u2019])?(?:articles?|art\.)\s*", re.IGNORECASE)
_SUFFIX = re.compile(r"(?:\s*,)?\s+(?:du|de\s+l['\u2019]|de\s+la|au)\s.*$", re.IGNORECASE)


def clean_number(reference: str) -> str:
    """ "art. 719 du CGI" is article 719."""
    return _SUFFIX.sub("", _PREFIX.sub("", reference)).strip(" .,;")


def find(
    store: Articles, number: str, on: date, code_id: str | None = None
) -> list[ArticleVersion]:
    """CGI first, then the book of procedures and the annexes."""
    found = store.find(number, on=on, code_id=code_id)
    order = {code: _CODE_ORDER.index(code) for code in _CODE_ORDER}
    return sorted(found, key=lambda v: (order.get(v.code_id, len(order)), v.cid))


def lookup(store: Articles, number: str, on: date, queries: Sequence[str]) -> list[Hit]:
    return [_hit(version, queries) for version in find(store, number, on)[:_MAX_VERSIONS]]


def _hit(version: ArticleVersion, queries: Sequence[str]) -> Hit:
    text = _excerpt(version, queries)
    return Hit(
        cid=version.cid,
        version_id=version.version_id,
        num=version.num,
        code_id=version.code_id,
        chunk_hash=hashlib.sha256(text.encode()).digest(),
        text=text,
        score=1.0,
        valid=DateRange(version.valid_from, version.valid_to),
    )


def _excerpt(version: ArticleVersion, queries: Sequence[str]) -> str:
    """The whole text, or of a long one the first line and those closest to the queries.

    Lines stay in order and are copied unchanged, so that a quote from one is verbatim.
    """
    text = version.text
    if len(text) <= _MAX_CHARS:
        return text
    lines = [text[a:b] for a, b in article_lines(version.body_html, version.body_text)]
    wanted = {word for query in queries for word in _words(query)}
    closest = sorted(range(1, len(lines)), key=lambda i: (-len(wanted & _words(lines[i])), i))
    kept: set[int] = set()
    size = 0
    for index in [0, *closest]:
        if size + len(lines[index]) <= _MAX_CHARS:
            kept.add(index)
            size += len(lines[index])
    return "\n".join(lines[i] for i in sorted(kept)) or text[:_MAX_CHARS]


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w{4,}", text.lower()))
