"""Check an answer against the corpus without any model.

The scorer (`millesime.evals.cases`) judges this module, so the two share only
`millesime.quantities`. Violation details are in French: they go back to the model for a repair.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import date
from enum import StrEnum
from fractions import Fraction
from typing import TYPE_CHECKING, Protocol

from pydantic import BaseModel

from millesime.article_text import article_lines
from millesime.quantities import (
    Quantity,
    find_quantities,
    normalise,
    parse_quantity,
    same_quantity,
)
from millesime.schema import Answer, Claim
from millesime.store.query import ArticleVersion

if TYPE_CHECKING:
    # Importing `millesime.dates` at run time would load the LLM client.
    from millesime.dates.models import AsOf

_MIN_QUOTE = 20


class Versions(Protocol):
    """What is read of `millesime.store.query.Store`."""

    def version(self, version_id: str) -> ArticleVersion | None: ...

    def in_force(self, cid: str, on: date) -> ArticleVersion | None: ...


class ViolationCode(StrEnum):
    UNKNOWN_VERSION = "unknown_version"
    NOT_IN_FORCE = "not_in_force"
    DATE_NOT_ASKED = "date_not_asked"
    QUOTE_NOT_VERBATIM = "quote_not_verbatim"
    QUOTE_TOO_SHORT = "quote_too_short"
    AMOUNT_NOT_IN_QUOTE = "amount_not_in_quote"
    CONDITION_NOT_IN_TEXT = "condition_not_in_text"
    DATE_WITHOUT_CLAIM = "date_without_claim"


class Violation(BaseModel, frozen=True):
    """`claim` is the position in the answer, None for the answer as a whole."""

    code: ViolationCode
    claim: int | None
    detail: str


class Notice(BaseModel, frozen=True):
    """A nota that limits when a cited version applies. `claim` is the first to cite it."""

    claim: int
    version_id: str
    nota: str


def verify(answer: Answer, as_of: AsOf, store: Versions, *, question: str) -> list[Violation]:
    violations: list[Violation] = []
    for index, claim in enumerate(answer.claims):
        violations += [
            Violation(code=code, claim=index, detail=detail)
            for code, detail in _check(claim, as_of, store, question)
        ]
    if answer.action == "answer" and as_of.kind == "compare":
        answered = {claim.on for claim in answer.claims}
        violations += [
            Violation(
                code=ViolationCode.DATE_WITHOUT_CLAIM,
                claim=None,
                detail=f"aucune affirmation pour la date {on.isoformat()}",
            )
            for on in as_of.dates
            if on not in answered
        ]
    return violations


def warnings(answer: Answer, store: Versions) -> list[Notice]:
    notices: dict[str, Notice] = {}
    for index, claim in enumerate(answer.claims):
        version = store.version(claim.version_id)
        if version is not None and _LIMITING_NOTA.search(normalise(version.nota)):
            notices.setdefault(
                claim.version_id,
                Notice(claim=index, version_id=claim.version_id, nota=version.nota),
            )
    return list(notices.values())


def _check(
    claim: Claim, as_of: AsOf, store: Versions, question: str
) -> list[tuple[ViolationCode, str]]:
    found: list[tuple[ViolationCode, str]] = []
    on = claim.on.isoformat()
    quote = normalise(claim.quote)
    version = store.version(claim.version_id)
    text = None if version is None else version.text

    if claim.on not in as_of.dates:
        found.append((ViolationCode.DATE_NOT_ASKED, f"la date {on} n'est pas demandée"))
    if version is None:
        found.append((ViolationCode.UNKNOWN_VERSION, "la version citée n'existe pas"))
    else:
        current = store.in_force(version.cid, claim.on)
        if current is None or current.version_id != claim.version_id:
            detail = f"le passage cité (article {version.num}) n'est pas en vigueur le {on}"
            found.append((ViolationCode.NOT_IN_FORCE, detail))
    if text is not None and (not quote or quote not in text):
        detail = f"la citation « {quote} » ne figure pas mot pour mot dans le passage"
        found.append((ViolationCode.QUOTE_NOT_VERBATIM, detail))
    if not quote_long_enough(quote, version):
        detail = f"la citation « {quote} » est trop courte et n'est pas une ligne entière"
        found.append((ViolationCode.QUOTE_TOO_SHORT, detail))
    if not states_amount(claim.value, claim.unit, quote, text):
        detail = f"la citation « {quote} » ne contient pas le montant {claim.value} {claim.unit}"
        found.append((ViolationCode.AMOUNT_NOT_IN_QUOTE, detail))
    if version is not None:
        sources = [version.text, normalise(question)]
        unbacked = [
            item
            for field in (claim.subject, claim.condition)
            for item in _unbacked(
                _without_given(normalise(field), version.num, as_of.dates), sources, as_of.dates
            )
        ]
        if unbacked:
            detail = "absent du texte et de la question : " + ", ".join(unbacked)
            found.append((ViolationCode.CONDITION_NOT_IN_TEXT, detail))
    return found


def quote_long_enough(quote: str, version: ArticleVersion | None) -> bool:
    """A short quote shows something only when it is a whole line of the article."""
    return len(quote) >= _MIN_QUOTE or (version is not None and quote in _lines(version))


def _lines(version: ArticleVersion) -> set[str]:
    text = version.text
    return {text[start:end] for start, end in article_lines(version.body_html, version.body_text)}


def states_amount(value: str, unit: str, quote: str, text: str | None) -> bool:
    """Whether the quote itself states the amount.

    It is read where it stands in the article when it is there. Read alone, a quote cut inside a
    number ("500 €" out of "1 500 €") would prove its tail.
    """
    stated = parse_quantity(value, unit)
    if stated is None:
        return False
    if text is None or not quote or quote not in text:
        return any(same_quantity(stated, q) for q in find_quantities(quote))
    starts = [match.start() for match in re.finditer(f"(?={re.escape(quote)})", text)]
    return any(
        same_quantity(stated, q)
        for q in find_quantities(text)
        for start in starts
        if start <= q.start and q.end <= start + len(quote)
    )


_MONTHS = (
    "janvier",
    "f[ée]vrier",
    "mars",
    "avril",
    "mai",
    "juin",
    "juillet",
    "ao[ûu]t",
    "septembre",
    "octobre",
    "novembre",
    "d[ée]cembre",
)
_DATE = re.compile(
    r"(?<!\d)(?:(?P<iso_year>\d{4})-(?P<iso_month>\d{2})-(?P<iso_day>\d{2})"
    r"|(?P<num_day>\d{1,2})[/.](?P<num_month>\d{1,2})[/.](?P<num_year>\d{4})"
    rf"|(?P<day>1er|\d{{1,2}})\s+(?P<month>{'|'.join(_MONTHS)})\s+(?P<year>\d{{4}}))(?!\d)",
    re.IGNORECASE,
)
_DIGITS = re.compile(r"(?<!\d)(?:\d{1,3}(?:[ .]\d{3})+(?!\d)|\d+)(?:[.,]\d+)?")
_NUMBER_WORD = (
    r"(?:une|un|deux|trois|quatorze|quatre|cinquante|cinq|six|sept|huit|neuf|dix|onze|douze"
    r"|treize|quinze|seize|vingts|vingt|trente|quarante|soixante|cents|cent)(?!\w)"
)
# The prefix of a printed number: "L.", "R*".
_NUMBER_PREFIX = re.compile(r"^[LRAD]\.?\s*\*?\s*")
# What makes "158" the start of the number of another article: "158-4", "158 bis", "158 A".
_NUMBER_GOES_ON = (
    r"(?![\w-]|[.,]\d|\s+(?i:bis|ter|quater|quinquies|sexies|septies|octies|nonies|decies)\b"
    r"|\s+(?!(?:CGI|LPF|[IVX]{1,4})\b)[A-Z]{1,3}\b)"
)
_SPELLED = re.compile(
    rf"(?<![\w-]){_NUMBER_WORD}(?:(?:\s+|-)(?:et(?:\s+|-))?{_NUMBER_WORD})*", re.IGNORECASE
)


def _without_given(field: str, num: str, asked: Sequence[date]) -> str:
    """`field` without what the model was given besides the texts: the cited article and dates.

    Each is taken out as a whole expression: its digits alone back no other number.
    """
    core = r"\s+".join(map(re.escape, _NUMBER_PREFIX.sub("", num).split()))
    given = [rf"\b(?i:art(?:icles?|\.))\s*(?:[LRAD]\.?\s*\*?\s*)?{core}{_NUMBER_GOES_ON}"]
    for day in asked:
        written = "1er" if day.day == 1 else str(day.day)
        # A day and a month without the year; with it, `_dates` reads them.
        given.append(rf"(?i:(?<!\d){written}\s+{_MONTHS[day.month - 1]}(?!\s+\d))")
    for expression in given:
        field = re.sub(expression, " ", field)
    return field


def _unbacked(field: str, sources: Sequence[str], asked: Sequence[date]) -> list[str]:
    """The dates, amounts and numbers of `field` that no source holds."""
    dates = set(asked).union(*(_dates(source).values() for source in sources))
    quantities = [q for source in sources for q in find_quantities(source)]
    numbers = set[Fraction]().union(*(_numbers(source) for source in sources))
    # "en 1999" restates an asked date; a year backs no amount.
    numbers |= {Fraction(day.year) for day in asked}
    bare = set[Fraction]().union(*(bare_numbers(source) for source in sources))

    missing: list[str] = []
    covered: list[tuple[int, int]] = []
    for (start, end), day in _dates(field).items():
        covered.append((start, end))
        if day not in dates:
            missing.append(field[start:end])
    for amount in find_quantities(field):
        covered.append((amount.start, amount.end))
        if not backed(amount, quantities, bare):
            missing.append(amount.raw)
    for match in _DIGITS.finditer(field):
        if any(start <= match.start() < end for start, end in covered):
            continue
        if _value(match[0]) not in numbers:
            missing.append(match[0])
    return missing


def backed(amount: Quantity, quantities: Sequence[Quantity], bare: set[Fraction]) -> bool:
    """Whether a text with these amounts and these numbers without a unit states `amount`."""
    return amount.value in bare or any(same_quantity(amount, q) for q in quantities)


def bare_numbers(text: str) -> set[Fraction]:
    """The numbers outside any amount: a table cell states one whose unit is in the header."""
    return _numbers(_without_amounts(text))


def _dates(text: str) -> dict[tuple[int, int], date]:
    """Each written date and where it stands."""
    found: dict[tuple[int, int], date] = {}
    for match in _DATE.finditer(text):
        if match["iso_year"]:
            parts = match["iso_year"], match["iso_month"], match["iso_day"]
        elif match["num_year"]:
            parts = match["num_year"], match["num_month"], match["num_day"]
        else:
            month = next(
                number
                for number, form in enumerate(_MONTHS, start=1)
                if re.fullmatch(form, match["month"], re.IGNORECASE)
            )
            parts = match["year"], str(month), match["day"].lower().removesuffix("er")
        year, month_number, day = (int(part) for part in parts)
        try:
            found[match.span()] = date(year, month_number, day)
        except ValueError:
            continue
    return found


def _numbers(text: str) -> set[Fraction]:
    """Every number written in digits or in words."""
    values = {_value(match[0]) for match in _DIGITS.finditer(text)}
    for match in _SPELLED.finditer(text):
        if read := parse_quantity(match[0], "an"):
            values.add(read.value)
    return values


def _value(digits: str) -> Fraction:
    whole = re.sub(r"[ .](?=\d{3}(?!\d))", "", digits)
    return Fraction(whole.replace(",", "."))


def _without_amounts(text: str) -> str:
    for amount in reversed(find_quantities(text)):
        text = f"{text[: amount.start]} {text[amount.end :]}"
    return text


# A nota that only names the amending text does not limit; one that says when or whether the
# version applies does.
_DAY_MONTH = rf"(?:1er|\d{{1,2}}) (?:{'|'.join(_MONTHS)})"
_YEAR = r"(?:19|20)\d\d"
_LIMITING_NOTA = re.compile(
    r"s'appliqu|applicable|[àa] compter|[àa] partir|\bouverts?\b|\bclos\b|jusqu'au"
    r"|entr(?:e|ent|era|eront) en (?:vigueur|application)|entrée en vigueur"
    r"|prend\w* effet|prennent effet|abrog|par dérogation|[àa] titre transitoire"
    r"|\b(?:voir|se reporter)\b[^.]{0,120}\b(?:loi|ordonnance)\b"
    r"|\bloi\b.{0,100}\b(?:conditions|dispositions|modalités) d'application"
    rf"|\b(?:avant|après|entre)\b[^.]{{0,30}}?\b(?:{_DAY_MONTH}|{_YEAR})"
    rf"|\bau titre d[^.]{{0,60}}?\b{_YEAR}\b",
    re.IGNORECASE,
)
