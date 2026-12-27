"""`regex-lookup`: the article, the code and the date as printed in the question.

It stands for what needs no retrieval at all, so it shares no parsing with the date resolver
and takes nothing from the caller. Any doubt is a miss.
"""

import re
from collections.abc import Iterator
from datetime import date

import psycopg
from psycopg.rows import TupleRow

from millesime.data.corpus import CODE_NAMES
from millesime.retrieval.hits import DateRange, Hit
from millesime.store.query import ArticleVersion, Store

_CODES = {name: code_id for code_id, name in CODE_NAMES.items()}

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
_WRITTEN_DATE = re.compile(rf"\b(1er|\d{{1,2}})\s+({'|'.join(_MONTHS)})\s+(\d{{4}})\b", re.I)
_ISO_DATE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_SLASH_DATE = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b")

# "en vigueur au" names the date of the text asked for; other dates are facts of the case.
_IN_FORCE_AT = re.compile(r"en vigueur\s+(?:au|le|à la date du)\s+$", re.I)

_SUFFIX = (
    r"(?:bis|ter|quater|quinquies|sexies|septies|octies|nonies|decies|undecies|duodecies"
    r"|terdecies|quaterdecies|quindecies|sexdecies|septdecies|octodecies|novodecies|vicies)"
)
# "1018 A bis", "46 quater-0 ZZG", "R*101-1": the letters of a number are capitals, and the
# abbreviation of a code is never one of them.
_NUMBER = (
    r"(?:[LRAD]\.?\s*\*?\s*)?\d+"
    rf"(?:\s*-\s*\d+|\s+{_SUFFIX}\b|\s+(?!(?:CGI|LPF|CCH|CSS|CMF)\b)(?-i:[A-Z]{{1,4}})(?![\w'\u2019]))*"
)
_REFERENCE = re.compile(rf"\b(?:(articles)|article|art\.)\s*({_NUMBER})", re.I)
_NEXT_IN_LIST = re.compile(rf"\s*(?:,|et|ou)\s+({_NUMBER})", re.I)

_GENERAL = r"(?:CGI|code général des impôts)"
_CODE = re.compile(
    rf"(?:annexe\s+(?P<before>IV|I{{1,3}})\s+(?:au|du)\s+{_GENERAL})"
    rf"|(?:{_GENERAL}\s*,?\s*annexe\s+(?P<after>IV|I{{1,3}}))"
    rf"|(?P<cgi>{_GENERAL})"
    r"|(?P<lpf>LPF|livre des procédures fiscales)"
    r"|(?P<other>CCH|CSS|CGCT|CMF|code\s+(?:de|des|du|civil|monétaire|rural|pénal)\b)",
    re.I,
)
# What may stand between a number and its code: "204 H, II du CGI".
_BEFORE_CODE = re.compile(
    r"(?:\s*,?\s*(?-i:[IVX]{1,5})\b|\s*,?\s*\d+°)*\s*,?\s*(?:(?:du|au)\s+|de\s+l['\u2019]\s*)?",
    re.I,
)
_FOREIGN = "other"


class RegexLookup:
    name = "regex-lookup"
    requires_date = False

    def __init__(self, conn: psycopg.Connection[TupleRow]) -> None:
        self._conn = conn
        self._store = Store(conn)

    def search(self, query: str, as_of: date | None, k: int) -> list[Hit]:
        """One hit or none; `as_of` is accepted and ignored. The hit's text is the first chunk."""
        on = _date_asked(query)
        if on is None:
            return []
        found: dict[str, ArticleVersion] = {}
        for number, code_id in _references(query):
            for version in self._matching(number, on, code_id):
                found[version.cid] = version
        if len(found) != 1:
            return []
        return self._hit(*found.values())[:k]

    def _matching(self, number: str, on: date, code_id: str | None) -> list[ArticleVersion]:
        # "1417 I" is paragraph I of article 1417, "302 bis ZI" is an article: the corpus
        # decides, by the longest beginning that is the number of some article.
        words = number.split()
        for length in range(len(words), 0, -1):
            candidate = " ".join(words[:length])
            if self._store.find(candidate, code_id=code_id):
                return self._store.find(candidate, on=on, code_id=code_id)
        return []

    def _hit(self, version: ArticleVersion) -> list[Hit]:
        row = self._conn.execute(
            "SELECT c.hash, c.body, c.prefix FROM chunk_version v JOIN chunk c USING (hash) "
            "WHERE v.version_id = %s ORDER BY v.position LIMIT 1",
            [version.version_id],
        ).fetchone()
        if row is None:
            return []
        return [
            Hit(
                cid=version.cid,
                version_id=version.version_id,
                num=version.num,
                code_id=version.code_id,
                chunk_hash=row[0],
                text=row[1],
                score=1.0,
                valid=DateRange(version.valid_from, version.valid_to),
                context=row[2],
            )
        ]


def _date_asked(prompt: str) -> date | None:
    """The date the text is asked for, else the only date of the prompt."""
    found = list(_dates(prompt))
    introduced = {on for start, on in found if _IN_FORCE_AT.search(prompt, 0, start)}
    candidates = introduced or {on for _, on in found}
    return candidates.pop() if len(candidates) == 1 else None


def _dates(prompt: str) -> Iterator[tuple[int, date]]:
    """Every valid date with the offset it starts at."""
    for match in _WRITTEN_DATE.finditer(prompt):
        day, month, year = match.groups()
        parts = (year, _MONTHS.index(month.lower()) + 1, day.lower().removesuffix("er"))
        yield from _valid(match.start(), *parts)
    for match in _ISO_DATE.finditer(prompt):
        yield from _valid(match.start(), *match.groups())
    for match in _SLASH_DATE.finditer(prompt):
        day, month, year = match.groups()
        yield from _valid(match.start(), year, month, day)


def _valid(start: int, year: str, month: str | int, day: str) -> Iterator[tuple[int, date]]:
    try:
        yield start, date(int(year), int(month), int(day))
    except ValueError:
        return


def _references(prompt: str) -> Iterator[tuple[str, str | None]]:
    """Each article number with its code, None when the question leaves the code open.

    A number followed by a code outside the corpus is dropped. A number with no code of its own
    takes the only code of the corpus the question names, if it names exactly one.
    """
    named = {code for match in _CODE.finditer(prompt) if (code := _code_of(match)) != _FOREIGN}
    default = named.pop() if len(named) == 1 else None
    for reference in _REFERENCE.finditer(prompt):
        numbers, end = [reference[2]], reference.end()
        while reference[1] and (following := _NEXT_IN_LIST.match(prompt, end)):
            numbers.append(following[1])
            end = following.end()
        between = _BEFORE_CODE.match(prompt, end)
        attached = _CODE.match(prompt, between.end() if between else end)
        code = _code_of(attached) if attached else default
        if code != _FOREIGN:
            yield from ((number, code) for number in numbers)


def _code_of(match: re.Match[str]) -> str:
    annex = match["before"] or match["after"]
    if annex:
        return _CODES[f"CGI annexe {annex.upper()}"]
    if match["cgi"]:
        return _CODES["CGI"]
    return _CODES["LPF"] if match["lpf"] else _FOREIGN
