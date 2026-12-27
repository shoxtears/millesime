"""Read each date of a question: what it comes to, and whether it is the date of the law.

A wrong date selects a wrong law without anyone noticing, so whatever cannot be read for certain
is reported as unresolved instead of being guessed around.
"""

import re
from dataclasses import dataclass, replace
from datetime import date, timedelta

from millesime.dates.calendar import add_months, period_end
from millesime.dates.expressions import (
    DAY,
    DURATION_UNIT,
    MONTH,
    NUMBER,
    Expression,
    count,
    find_expressions,
    fold,
    stray_years,
)
from millesime.dates.models import Candidate, ParseResult, Role

_CONFIDENCE = {"day": 0.95, "month": 0.7, "quarter": 0.65, "semester": 0.65, "year": 0.6}


def _ending(pattern: str) -> re.Pattern[str]:
    """A pattern for the words that lead up to a date."""
    return re.compile(rf"(?:{pattern})\Z", re.IGNORECASE)


_TITLE = _ending(
    r"\b(?:loi|décret|ordonnance|arrêté|circulaire|instruction|directive|règlement|arrêt|décision)"
    r"(?:[\s-]+(?:loi|programme|cadre|organique|ministériel|préfectoral|d'application"
    r"|n°\s*[\w./-]+|de\s+finances|rectificative|[LR]\d+))*"
    r"\s+(?:(?:en\s+date\s+)?(?:du|de|pour)\s+)?"
)
_BEFORE_LAW = _ending(
    r"\bavant\s+(?:l'entrée\s+en\s+vigueur\s+de\s+)?"
    r"(?:la\s+loi|la\s+réforme|l'ordonnance|le\s+décret)\b[^,.;:?!]{0,40}?\bdu\s+"
)
_PARTICIPLE = (
    r"\b(?!(?:appliqué|fixé|prévu|retenu|été|évolué|changé|varié|passé|société|activité"
    r"|propriété|comité|qualité|durée|année|indemnité|entité|marché)(?:e?s)?\b)"
    r"(?:(?:mis|conclu|acquis|construit|ouvert|souscrit|émis|inscrit|né|établi|produit)(?:e?s|e)?"
    r"|\w{3,}é(?:e?s|e)?)(?!\w)"
)
_CONDITION = _ending(
    rf"(?:{_PARTICIPLE}[^.;:?!]{{0,40}}?"
    r"(?:\b(?:avant|après|depuis|à\s+compter\s+d[eu]|à\s+partir\s+d[eu]|jusqu'(?:au|en)"
    r"|(?:antérieurement|postérieurement)\s+(?:au|à))\b(?:\s+(?:le|la\s+loi\s+du))?"
    r"|\bentre\b[^.;:?!]{0,30}?)"
    r"|\b(?:antérieure?s?|postérieure?s?)\s+(?:au|à)"
    # A birth date describes the person, never which law applies.
    r"|\bnée?s?\s+(?:le|en))\s*"
)
_EVENT = _ending(
    r"\b(?:décès|décédée?|mort|morte|acte|donation|succession|cession|cédée?s?|vente|vendue?s?"
    r"|bail|mutation|apport|signée?|conclue?|survenue?|intervenue?|réalisée?)\b"
    r"[^.;:?!]{0,30}?\b(?:le|du|au|en)\s+"
)
_OBSERVATION = _ending(
    r"(?:\b(?:nous\s+sommes|on\s+est)"
    r"|\b(?:question|demande)\s+(?:est\s+)?posée\s+(?:le|en)"
    r"|\b(?:dossier|situation|question)\s+(?:est\s+)?"
    r"(?:examinée?|étudiée?|instruite?|revue?|analysée?)\s+(?:le|en)"
    r"|\b(?:contrôle|vérification)(?:\s+(?:fiscale?|de\s+comptabilité))?(?:\s+est)?"
    r"(?:\s+(?:engagée?|ouverte?|réalisée?|notifiée?))?\s+(?:le|en|du)"
    r"|\b(?:je|on|nous)\s+(?:vous\s+)?(?:interroge|consulte|examine|étudie)\w*"
    r"[^.;:?!]{0,20}?\s(?:le|en))\s+(?:le\s+)?"
)

# Says when the taxpayer or the property began, which the rule may test without being of that day.
_ORIGIN = _ending(r"\b(?:constitué|créé|achevé|construit|immatriculé)e?s?\s+(?:(?:en|le)\s+)?")
# Income tax is triggered on 31 December, so the law of an income year is the one of that day.
_INCOME = re.compile(r"(?:au\s+titre\s+des\s+)?revenus\b", re.IGNORECASE)

_OFFSET = rf"(?P<count>{NUMBER})\s+(?P<unit>{DURATION_UNIT})\s+(?:jour\s+pour\s+jour\s+)?"
_OFFSET_BEFORE = _ending(rf"{_OFFSET}(?P<direction>après|avant)\s+(?:le\s+|la\s+date\s+du\s+)?")
# An offset inside a time limit is a condition of the rule, not a date.
_TIME_LIMIT = _ending(
    r"\b(?:dans|délai\s+de|au\s+moins|au\s+plus|moins\s+de|plus\s+de)\s+(?:les\s+)?"
)
_OFFSET_AFTER = re.compile(
    rf"{_OFFSET}(?P<direction>plus\s+tard|plus\s+tôt|(?:après|avant)(?:\s+cette\s+date)?(?!\w))",
    re.IGNORECASE,
)
_CORRECTION = re.compile(r"\s*,?\s*(?:moins|plus|et)\s+(?:un|une|\d+)\s", re.IGNORECASE)

_SHIFTS = {
    "veille": (_ending(r"\bveille\s+(?:du|de\s+la\s+date\s+du)\s+"), -1),
    "lendemain": (_ending(r"\blendemain\s+(?:du|de\s+la\s+date\s+du)\s+"), 1),
}
_BOUNDS = (
    (
        _ending(
            r"\bdernier\s+jour\s+(?:de\s+(?:l'exercice\s+clos\s+(?:en\s+)?)?|du\s+mois\s+de\s+|d')"
        ),
        "last",
    ),
    (_ending(r"\bpremier\s+jour\s+(?:de\s+|du\s+mois\s+de\s+|d')"), "first"),
    (_ending(r"\bfin\s+(?:de\s+|du\s+|d')?"), "last"),
    (_ending(r"\bdébut\s+(?:de\s+|du\s+|d')?"), "first"),
    (_ending(r"\bexercice\s+clos\s+(?:en\s+|au\s+cours\s+de\s+)?"), "last"),
)
_BEFORE = _ending(r"\bavant\s+(?:le\s+|la\s+date\s+du\s+)?")

_TODAY = re.compile(
    r"(?<!\w)(?:aujourd'hui|en\s+vigueur\s+actuellement|actuellement|à\s+ce\s+jour"
    r"|à\s+l'heure\s+actuelle|en\s+ce\s+moment|de\s+nos\s+jours|actuel(?:le)?s?)(?!\w)",
    re.IGNORECASE,
)
_UNREADABLE = re.compile(
    r"(?<!\w)(?:l'an(?:née)?\s+(?:derni(?:er|ère)|passée?|prochaine?|suivante|précédente)"
    r"|(?:le\s+)?mois\s+(?:dernier|prochain|suivant|précédent)"
    rf"|il\s+y\s+a\s+{NUMBER}\s+{DURATION_UNIT}"
    rf"|dans\s+(?:\d+|un|une|deux|trois|cinq|six|dix)\s+{DURATION_UNIT}"
    r"|hier|demain|(?:à\s+)?(?:la\s+même|cette\s+même)\s+date"
    rf"|{DAY}\s+{MONTH}|en\s+{MONTH})(?!\w)",
    re.IGNORECASE,
)

_COMPARING = re.compile(
    r"par\s+rapport|\bcompar|\bdifférence|\bévolu|\bchangé|\bversus\b|\bvs\b", re.IGNORECASE
)
_LINK = re.compile(
    r"\s*,?\s*(?:et\s+puis|et\s+non|et|puis|ou|contre)\s+(?:(?:au|en|le|à\s+la\s+date\s+du)\s+)?",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class _Reading:
    value: date
    start: int
    end: int
    role: Role
    rule: str
    confidence: float
    event: bool = False
    income: bool = False
    origin: bool = False


def parse(question: str, today: date) -> ParseResult:
    """Every date candidate in order of appearance. Pure: no model, no clock."""
    folded = fold(question)
    expressions = find_expressions(folded)
    readings: list[_Reading] = []
    unresolved: list[str] = []
    for expression in expressions:
        if expression.value is None:
            unresolved.append(question[expression.start : expression.end])
        else:
            previous = readings[-1] if readings else None
            value, income = _income_day(folded, expression, expression.value, previous)
            reading = _read(folded, expression, value)
            origin = _ORIGIN.search(folded, 0, expression.start) is not None
            readings.append(replace(reading, income=income, origin=origin))

    consumed: list[tuple[int, int]] = [(r.start, r.end) for r in readings]
    consumed += [(e.start, e.end) for e in expressions]
    for offset in _OFFSET_AFTER.finditer(folded):
        if any(start <= offset.start() < end for start, end in consumed):
            continue
        if _TIME_LIMIT.search(folded, 0, offset.start()):
            continue
        shifted = _shift_previous(folded, offset, readings)
        if shifted is None:
            unresolved.append(question[offset.start() : offset.end()])
        consumed.append((offset.start(), offset.end()))

    readings += [
        _Reading(today, m.start(), m.end(), "law", "today", 0.95) for m in _TODAY.finditer(folded)
    ]
    readings.sort(key=lambda r: r.start)

    leftovers = [*stray_years(folded, expressions), *_UNREADABLE.finditer(folded)]
    for match in sorted(leftovers, key=lambda m: m.start()):
        if not any(start < match.end() and match.start() < end for start, end in consumed):
            unresolved.append(question[match.start() : match.end()])
            consumed.append((match.start(), match.end()))

    readings = _set_aside_origins(readings)
    comparison = _compares(folded, readings)
    if not comparison:
        readings = _set_aside_asking_day(readings)
    if not any(r.role == "law" for r in readings):
        # With no other date, the day the question is asked is the one it is about.
        readings = [_with_role(r, "law") if r.role == "observation" else r for r in readings]

    candidates = tuple(
        Candidate(
            date=r.value,
            start=r.start,
            end=r.end,
            text=question[r.start : r.end],
            role=r.role,
            rule=r.rule,
            confidence=r.confidence,
        )
        for r in readings
    )
    return ParseResult(candidates=candidates, unresolved=tuple(unresolved), comparison=comparison)


def _read(folded: str, expression: Expression, value: date) -> _Reading:
    """Apply the words leading up to a date: they shift it, bound it or set it aside."""
    start, end, precision = expression.start, expression.end, expression.precision
    before = folded[:start]
    confidence = _CONFIDENCE[precision]
    event = _EVENT.search(before) is not None
    reading = _Reading(value, start, end, "law", expression.rule, confidence, event)

    if _CONDITION.search(before):
        return _with_role(reading, "condition")
    if law := _BEFORE_LAW.search(before):
        return _Reading(value - timedelta(days=1), law.start(), end, "law", "before_law", 0.4)
    if _TITLE.search(before):
        return _with_role(reading, "title")

    for pattern, bound in _BOUNDS:
        if (match := pattern.search(before)) and precision != "day":
            bounded = period_end(value, precision) if bound == "last" else value
            return _Reading(bounded, match.start(), end, "law", f"{bound}_day", confidence, event)
    for rule, (pattern, days) in _SHIFTS.items():
        if match := pattern.search(before):
            shifted = value + timedelta(days=days)
            return _Reading(shifted, match.start(), end, "law", rule, confidence)
    if match := _OFFSET_BEFORE.search(before):
        number = count(match["count"])
        if number is not None and not _TIME_LIMIT.search(before, 0, match.start()):
            direction = -1 if match["direction"].lower() == "avant" else 1
            shifted = _add(value, direction * number, match["unit"])
            return _Reading(shifted, match.start(), end, "law", "offset", confidence - 0.05)
    if match := _BEFORE.search(before):
        return _Reading(value - timedelta(days=1), match.start(), end, "law", "before", 0.5)
    if _OBSERVATION.search(before):
        return _with_role(reading, "observation")
    return reading


def _income_day(
    folded: str, expression: Expression, value: date, previous: _Reading | None
) -> tuple[date, bool]:
    """31 December for a year of income, including one listed after another ("2017 et 2018")."""
    if expression.precision != "year":
        return value, False
    listed = (
        previous is not None
        and previous.income
        and folded[expression.start : expression.end].isdigit()
        and _LINK.fullmatch(folded, previous.end, expression.start) is not None
    )
    if listed or _INCOME.match(folded, expression.start):
        return period_end(value, "year"), True
    return value, False


def _with_role(reading: _Reading, role: Role) -> _Reading:
    return replace(reading, role=role)


def _add(value: date, number: int, unit: str) -> date:
    unit = unit.lower()
    if unit.startswith("jour"):
        return value + timedelta(days=number)
    if unit.startswith("semaine"):
        return value + timedelta(weeks=number)
    return add_months(value, number if unit == "mois" else 12 * number)


def _shift_previous(
    folded: str, offset: re.Match[str], readings: list[_Reading]
) -> _Reading | None:
    """Move the only earlier date by an offset that refers back to it, or give up."""
    direction = offset["direction"].lower()
    refers_back = direction.startswith("plus") or direction.endswith("date")
    earlier = [r for r in readings if r.role == "law" and r.end <= offset.start()]
    number = count(offset["count"])
    if not refers_back or len(earlier) != 1 or number is None:
        return None
    if _CORRECTION.match(folded, offset.end()):
        return None
    base = earlier[0]
    sign = -1 if direction.endswith("tôt") or direction.startswith("avant") else 1
    shifted = _Reading(
        _add(base.value, sign * number, offset["unit"]),
        base.start,
        offset.end(),
        "law",
        "offset",
        base.confidence - 0.05,
    )
    readings[readings.index(base)] = shifted
    return shifted


def _compares(folded: str, readings: list[_Reading]) -> bool:
    law = [r for r in readings if r.role == "law"]
    if len(law) != 2 or law[0].value == law[1].value:
        return False
    between = folded[law[0].end : law[1].start]
    return _COMPARING.search(folded) is not None or _LINK.fullmatch(between) is not None


def _set_aside_origins(readings: list[_Reading]) -> list[_Reading]:
    """The date something began is a condition of the rule when another date can carry the law."""
    if not any(r.role == "law" and not r.origin for r in readings):
        return readings
    return [_with_role(r, "condition") if r.role == "law" and r.origin else r for r in readings]


def _set_aside_asking_day(readings: list[_Reading]) -> list[_Reading]:
    """Next to a date carried by an event, "aujourd'hui" says when the question is asked."""
    if not any(r.role == "law" and r.event for r in readings):
        return readings
    return [_with_role(r, "observation") if r.rule == "today" else r for r in readings]
