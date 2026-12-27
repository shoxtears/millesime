"""Dates as they are written, before any reading of what they are for."""

import re
from dataclasses import dataclass
from datetime import date

from millesime.dates.calendar import Precision, add_months
from millesime.quantities import parse_quantity

MONTH = (
    r"(?:janvier|f[eé]vrier|mars|avril|mai|juin|juillet|ao[uû]t"
    r"|septembre|octobre|novembre|d[eé]cembre)(?!\w)"
)
YEAR = r"(?:1[89]|20)\d\d"
DAY = r"(?<![\w/.,-])(?:1er|premier|[12]\d|3[01]|0?[1-9])"
# A duration's count, in digits or in words; `count` reads it.
NUMBER = r"(?<![\w.,])(?:\d+|(?:[a-z]+-)*[a-z]+(?:\s+et\s+un)?)"
DURATION_UNIT = r"(?:jours?|semaines?|mois|ans?|années?)(?!\w)"
# Words that stand for the day the question is asked.
TODAY = re.compile(
    r"(?<!\w)(?:aujourd'hui|en\s+vigueur\s+actuellement|actuellement|à\s+ce\s+jour"
    r"|à\s+l'heure\s+actuelle|en\s+ce\s+moment|de\s+nos\s+jours|à\s+présent|maintenant"
    r"|actuel(?:le)?s?)(?!\w)",
    re.IGNORECASE,
)

_MONTH_PREFIXES = ("ja", "f", "mar", "av", "mai", "juin", "juil", "ao", "s", "o", "n", "d")
_ORDINALS = {
    "premier": 1,
    "1er": 1,
    "deuxième": 2,
    "second": 2,
    "2e": 2,
    "2ème": 2,
    "troisième": 3,
    "3e": 3,
    "3ème": 3,
    "quatrième": 4,
    "4e": 4,
    "4ème": 4,
}

_AMOUNT_FOLLOWS = r"(?!\w|[/-]|[.,]\d|\s*(?:€|euros?\b|francs?\b|(?-i:F)\b))"
_YEAR_CUE = (
    r"(?<![\w-])(?:au\s+titre\s+des\s+revenus(?:\s+de(?:\s+l'année)?)?"
    r"|au\s+titre\s+de(?:\s+l'(?:année|exercice))?"
    r"|revenus(?:\s+(?:perçus\s+en|de(?:\s+l'année)?))?"
    r"|au\s+cours\s+de(?:\s+l'année)?"
    r"|(?:l')?année(?:\s+civile)?|courant|millésime|exercice|en|pour|entre"
    r"|(?<=rapport\s)à)"
)

_PATTERNS = {
    "iso": r"(?<![\w/.-])(?P<y>\d{4})-(?P<m>\d\d)-(?P<d>\d\d)(?![\w-])",
    "numeric": (
        r"(?<![\w/.-])(?P<d>\d{1,2})(?P<sep>[/.-])(?P<m>\d{1,2})(?P=sep)(?P<y>\d{4})"
        r"(?![\w/-]|\.\d)"
    ),
    "spelled": (
        rf"{DAY}(?:\s+|(?<=1)er\s+)(?P<month>{MONTH})\s+(?:de\s+l'année\s+)?"
        rf"(?P<y>{YEAR})(?!\w)"
    ),
    "same_year": (
        rf"{DAY}\s+(?P<month>{MONTH})\s+(?:de\s+la\s+même\s+année|de\s+cette\s+(?:même\s+)?année"
        r"|de\s+l'année\s+(?P<shift>suivante|précédente))"
    ),
    "quarter": (
        r"(?<!\w)(?P<rank>" + "|".join(_ORDINALS) + r")\s+(?P<span>trimestre|semestre)\s+"
        rf"(?:de\s+(?:l'année\s+)?)?(?P<y>{YEAR})(?!\w)"
    ),
    "month": rf"(?<![\w-])(?P<month>{MONTH})\s+(?:de\s+l'année\s+)?(?P<y>{YEAR}){_AMOUNT_FOLLOWS}",
    "year": rf"{_YEAR_CUE}\s+(?P<y>{YEAR}){_AMOUNT_FOLLOWS}",
}
# Years that need no cue of their own because of what stands just before them.
_LED_YEAR = re.compile(rf"(?<![\w/.-])(?P<y>{YEAR}){_AMOUNT_FOLLOWS}", re.IGNORECASE)
_LEAD = re.compile(r"(?:\bfin|\bdébut(?:\s+de)?|\bavant|\baprès)\s+\Z", re.IGNORECASE)
_LIST_LINK = re.compile(r"\s*,?\s*(?:et|puis|ou)\s+\Z", re.IGNORECASE)
_AFTER_ARTICLE = re.compile(
    r"\b(?:articles?|art\.)\s+(?:(?:[LRDA]\.?\s*)?\d[\w-]*(?:\s+(?-i:[A-Z]{1,3}))?"
    r"\s*(?:,|\bet\b|\bou\b|\bà\b)\s*)*(?:[LRDA]\.?\s*)?\Z",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class Expression:
    """`value` is the first day of the period written; None when no calendar holds it."""

    start: int
    end: int
    value: date | None
    precision: Precision
    rule: str


def fold(text: str) -> str:
    """Plain apostrophes, same length, so that offsets stay valid in the original."""
    return text.replace("\u2019", "'").replace("\u2018", "'")


def count(written: str) -> int | None:
    quantity = parse_quantity(written.lower(), "jour")
    return None if quantity is None else int(quantity.value)


def find_expressions(folded: str) -> list[Expression]:
    """Non-overlapping dates in order of appearance."""
    found: list[Expression] = []
    for rule, pattern in _PATTERNS.items():
        for match in re.finditer(pattern, folded, re.IGNORECASE):
            if _overlaps(match.start(), match.end(), found):
                continue
            if rule == "year" and _AFTER_ARTICLE.search(folded, 0, match.start("y")):
                continue
            value, precision = _value(rule, match, found)
            found.append(Expression(match.start(), match.end(), value, precision, rule))
    for match in _LED_YEAR.finditer(folded):
        if _overlaps(match.start(), match.end(), found) or _AFTER_ARTICLE.search(
            folded, 0, match.start()
        ):
            continue
        before = folded[: match.start()]
        listed = _LIST_LINK.search(before)
        if _LEAD.search(before) or (listed and any(e.end == listed.start() for e in found)):
            value = date(int(match["y"]), 1, 1)
            found.append(Expression(match.start(), match.end(), value, "year", "year"))
    return sorted(found, key=lambda e: e.start)


def stray_years(folded: str, found: list[Expression]) -> list[re.Match[str]]:
    """Years left over that are neither an article number nor an amount."""
    return [
        match
        for match in _LED_YEAR.finditer(folded)
        if not _overlaps(match.start(), match.end(), found)
        and not _AFTER_ARTICLE.search(folded, 0, match.start())
    ]


def _overlaps(start: int, end: int, found: list[Expression]) -> bool:
    return any(start < e.end and e.start < end for e in found)


def _month_number(name: str) -> int:
    lower = name.lower()
    return next(n for n, prefix in enumerate(_MONTH_PREFIXES, 1) if lower.startswith(prefix))


def _value(
    rule: str, match: re.Match[str], earlier: list[Expression]
) -> tuple[date | None, Precision]:
    parts = match.groupdict()
    precision: Precision = "day"
    try:
        match rule:
            case "iso" | "numeric":
                return date(int(parts["y"]), int(parts["m"]), int(parts["d"])), precision
            case "spelled":
                day = _day(match[0])
                return date(int(parts["y"]), _month_number(parts["month"]), day), precision
            case "same_year":
                previous = [e for e in earlier if e.value and e.start < match.start()]
                if not previous:
                    return None, precision
                reference = max(previous, key=lambda e: e.start).value
                assert reference is not None
                shift = {"suivante": 1, "précédente": -1}.get((parts["shift"] or "").lower(), 0)
                month = _month_number(parts["month"])
                return date(reference.year + shift, month, _day(match[0])), precision
            case "quarter":
                precision = "quarter" if parts["span"].lower() == "trimestre" else "semester"
                length = 3 if precision == "quarter" else 6
                rank = _ORDINALS[parts["rank"].lower()]
                if rank * length > 12:
                    return None, precision
                return add_months(date(int(parts["y"]), 1, 1), (rank - 1) * length), precision
            case "month":
                return date(int(parts["y"]), _month_number(parts["month"]), 1), "month"
            case _:
                return date(int(parts["y"]), 1, 1), "year"
    except ValueError:
        return None, precision


def _day(written: str) -> int:
    first = written.split()[0].lower()
    return 1 if first in ("1er", "premier") else int(first)
