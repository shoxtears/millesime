"""What makes a passage a possible trap, read from the text by program.

A pattern only proposes material. The writer and two blind readings decide whether it holds.
"""

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import date

from millesime.article_text import article_lines
from millesime.data.corpus import RawVersion
from millesime.quantities import Quantity, Unit, find_quantities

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
_DAY = rf"(?P<day>1er|\d{{1,2}}) (?P<month>{'|'.join(_MONTHS)}) (?P<year>(?:19|20)\d\d)"
_POPULATION = (
    r"(?:ouvert|clos|conclu|acquis|délivré|souscrit|émis|réalisé|engagé|déposé|perçu|versé"
    r"|accordé|octroyé|signé|consenti|transmis|cédé|construit|achevé|immatriculé|agréé|créé)"
    r"(?:e|s|es)?"
)
# Who or what a date selects: "les contrats conclus à compter du ...".
_DATED_POPULATION = re.compile(
    rf"\b{_POPULATION}\s+(?:[àa] compter du|[àa] partir du|depuis le|après le|avant le|jusqu'au)"
    rf"\s+{_DAY}",
    re.IGNORECASE,
)
_FROM_DAY = re.compile(rf"\b(?:[àa] compter|[àa] partir)\s+du\s+{_DAY}", re.IGNORECASE)
_FOR_YEAR = re.compile(
    r"\b(?:au titre (?:de l'année|des années|de l'exercice|des exercices(?: clos en)?"
    r"|des revenus de(?: l'année)?)"
    r"|[àa] compter (?:de l'année|de l'imposition des revenus de(?: l'année)?))"
    r"\s+(?P<year>(?:19|20)\d\d)",
    re.IGNORECASE,
)
_APPLIES = re.compile(r"s'appliqu|\bapplicables?\b|entrent? en vigueur|prend\w* effet", re.I)
_EXCEPTION = re.compile(
    r"\btoutefois\b|\bpar dérogation\b|\bne s'appliquent? pas\b|\bn'est pas applicable\b"
    r"|\best porté(?:e)? à\b|\best réduit(?:e)? à\b",
    re.IGNORECASE,
)
_SUFFIX = r"(?:bis|ter|quater|quinquies|sexies|septies|octies|nonies|[a-z]*(?:decies|vicies))\b"
_NUMBER = (
    rf"(?:L\.?\s?\*?\d+(?:-\d+)*(?:\s{_SUFFIX})?(?:\s(?-i:[A-Z]{{1,3}})\b)?"
    rf"|\d+(?:\s{_SUFFIX})?(?:[\s-](?:0?(?-i:[A-Z]{{1,3}})\b|\d+(?!\d)))*)"
)
# "dans la limite prévue à l'article 81": what is taken from the other article, then its number.
_NAMED = re.compile(
    r"(?P<what>montants?|limites?|plafonds?|taux|seuils?|tarifs?|abattements?|durées?|délais?)"
    r"(?:[^.;]{0,80}?)\b(?:mentionn|prév|fix|défin|vis|indiqu)(?P<agreement>(?:é|u|i)e?s?)\b"
    r"\s+(?:[^.;]{0,30}?)?(?:à|aux)\s+(?:[^.;:]{0,40}?de\s+)?l(?:'|es )articles?\s+"
    rf"(?P<num>{_NUMBER})"
    r"(?P<tail>(?:\s+(?:du|de la|de l'|des)\s?[^,.;]{0,40})?)",
    re.IGNORECASE,
)
_CGI_TAIL = re.compile(r"\s*du code général des impôts", re.IGNORECASE)
_ELSEWHERE = re.compile(
    r"\s*(?:du (?:code|livre|même|décret|règlement|traité)|de la (?:loi|directive|convention)"
    r"|de l'(?:annexe|ordonnance|arrêté)|des? (?:loi|décret|ordonnance))",
    re.IGNORECASE,
)
_SENTENCE_END = re.compile(
    r"(?<=[.!?;])(?<!\b[LRDA]\.)(?<!\bart\.) (?=[A-ZÀÂÉÈÊÎÔÙÇ«]|\d{1,2}(?:°|\.\s)|[a-z]\))"
)
_UNITS_OF = {
    "taux": (Unit.PERCENT,),
    "montant": (Unit.EUR, Unit.FRF, Unit.PERCENT),
    "limite": (Unit.EUR, Unit.FRF, Unit.PERCENT),
    "plafond": (Unit.EUR, Unit.FRF),
    "seuil": (Unit.EUR, Unit.FRF, Unit.PERCENT),
    "tarif": (Unit.EUR, Unit.FRF, Unit.PERCENT),
    "abattement": (Unit.EUR, Unit.FRF, Unit.PERCENT),
    "durée": (Unit.YEAR, Unit.MONTH, Unit.DAY, Unit.HOUR),
    "délai": (Unit.YEAR, Unit.MONTH, Unit.DAY),
}
_WINDOW_CHARS = 2_500
# Closer to the start of the version than this, a date is how the version was dated.
_SAME_DAYS = 31
# "supérieur à 20 %" is a condition of the rule, not an amount it gives.
_THRESHOLD = re.compile(
    r"(?:supérieure?s?|inférieure?s?|excèd\w*|dépass\w*|au moins|au plus|plus de|moins de)"
    r"(?:\s+(?:à|de|ou égale?s? à))?\s*$",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class Stretch:
    """A sentence as offsets into the canonical text of its version."""

    start: int
    end: int


@dataclass(frozen=True, slots=True)
class Dated:
    """A date a version states for applying an amount, other than its own start."""

    at: Stretch
    day: date
    population: bool


@dataclass(frozen=True, slots=True)
class Reference:
    """Another article of which a sentence takes an amount."""

    at: Stretch
    num: str
    code: str
    """"CGI", "LPF" or "" for the code of the article that says it."""
    units: tuple[Unit, ...]


def sentences(version: RawVersion, text: str) -> list[Stretch]:
    """Sentences in order; a table row stays whole, so that its label stays with its figures."""
    found: list[Stretch] = []
    for start, end in article_lines(version.html, version.text):
        if " | " not in text[start:end]:
            for match in _SENTENCE_END.finditer(text, start, end):
                found.append(Stretch(start, match.start()))
                start = match.end()
        found.append(Stretch(start, end))
    return found


def window(version: RawVersion, text: str, at: Stretch) -> str:
    """Whole lines around a sentence, a verbatim part of the text a span can be found in."""
    lines = article_lines(version.html, version.text)
    held = [n for n, (a, b) in enumerate(lines) if a < at.end and b > at.start]
    if not held or lines[held[-1]][1] - lines[held[0]][0] > _WINDOW_CHARS:
        start = max(0, at.start - _WINDOW_CHARS // 4)
        return text[start : start + _WINDOW_CHARS]
    first, last = held[0], held[-1]
    grown = True
    while grown:
        grown = False
        if first and lines[last][1] - lines[first - 1][0] <= _WINDOW_CHARS:
            first, grown = first - 1, True
        if last + 1 < len(lines) and lines[last + 1][1] - lines[first][0] <= _WINDOW_CHARS:
            last, grown = last + 1, True
    return text[lines[first][0] : lines[last][1]]


def states_application(text: str) -> bool:
    """A sentence or nota that says from when, or for whom, something applies."""
    if _DATED_POPULATION.search(text) or _FOR_YEAR.search(text):
        return True
    return bool(_APPLIES.search(text) and (_FROM_DAY.search(text) or re.search(r"20\d\d", text)))


def application_dates(text: str, found: Sequence[Stretch], valid_from: date) -> Iterator[Dated]:
    """Sentences whose amount depends on a date or population other than the version's start."""
    for n, at in enumerate(found):
        sentence = text[at.start : at.end]
        amounts = find_quantities(sentence)
        if not amounts:
            continue
        for pattern in (_DATED_POPULATION, _FROM_DAY, _FOR_YEAR):
            if (match := pattern.search(sentence)) is None:
                continue
            day = _day(match)
            if day is None:
                continue
            population = pattern is _DATED_POPULATION
            if pattern is _FOR_YEAR:
                if day.year <= valid_from.year:
                    continue
            # A date already past when the version starts only matters if it splits regimes.
            elif day <= valid_from and not (population and _two_regimes(text, found, n)):
                continue
            if abs((day - valid_from).days) > _SAME_DAYS:
                yield Dated(at, day, population)
                break


def _day(match: re.Match[str]) -> date | None:
    parts = match.groupdict()
    if not parts.get("month"):
        return date(int(parts["year"]), 1, 1)
    number = 1 if parts["day"].lower() == "1er" else int(parts["day"])
    try:
        return date(int(parts["year"]), _MONTHS.index(parts["month"].lower()) + 1, number)
    except ValueError:
        return None


def _two_regimes(text: str, found: Sequence[Stretch], n: int) -> bool:
    """Two dates and two amounts of one unit close by: a past date then splits the rule."""
    near = [text[at.start : at.end] for at in found[max(0, n - 2) : n + 3]]
    days = {m[0].lower() for sentence in near for m in re.finditer(_DAY, sentence, re.I)}
    amounts = [q for sentence in near for q in find_quantities(sentence)]
    return len(days) > 1 and any(_other(a, b) for a in amounts for b in amounts)


def names_another_day(text: str, valid_from: date) -> bool:
    """ "à compter du" a day that is not the one the version starts on."""
    days = (_day(match) for match in _FROM_DAY.finditer(text))
    return any(day and abs((day - valid_from).days) > _SAME_DAYS for day in days)


def _given(sentence: str) -> list[Quantity]:
    """Amounts a sentence gives, without those that only set a threshold."""
    return [q for q in find_quantities(sentence) if not _THRESHOLD.search(sentence[: q.start])]


def exceptions(text: str, found: Sequence[Stretch]) -> Iterator[Stretch]:
    """From the general rule to the exception: two amounts of one unit, the second after
    the words that open the exception.
    """
    amounts = [_given(text[at.start : at.end]) for at in found]
    for n, at in enumerate(found):
        sentence = text[at.start : at.end]
        if " | " in sentence or (trigger := _EXCEPTION.search(sentence)) is None:
            continue
        inside = [q for q in amounts[n] if q.start >= trigger.start()]
        after = n
        if not inside and n + 1 < len(found):
            inside, after = amounts[n + 1], n + 1
        first = max(0, n - 2)
        before = [(m, q) for m in range(first, n) for q in amounts[m]]
        before += [(n, q) for q in amounts[n] if q.end <= trigger.start()]
        general = [m for m, q in before if any(_other(q, e) for e in inside)]
        if general:
            yield Stretch(found[min(general)].start, max(at.end, found[after].end))


def _other(general: Quantity, exception: Quantity) -> bool:
    return general.unit is exception.unit and general.value != exception.value


def references(text: str, found: Sequence[Stretch]) -> Iterator[Reference]:
    """Sentences that take an amount, limit, rate or period from a numbered article."""
    for at in found:
        for match in _NAMED.finditer(text, at.start, at.end):
            tail = match["tail"]
            if _CGI_TAIL.match(tail):
                code = "CGI"
            elif _ELSEWHERE.match(tail):
                continue
            else:
                code = ""
            num = re.sub(r"^L\.?\s?\*?", "L", match["num"])
            if num.startswith("L"):
                code = "LPF"
            what = match["what"].lower()
            noun = what if what in _UNITS_OF else what.removesuffix("s")
            if not _agrees(noun, match["agreement"].lower()):
                continue
            units = _UNITS_OF[noun]
            if any(q.unit in units for q in find_quantities(match[0])):
                # "dans le délai d'un mois prévu à l'article": nothing is left to fetch.
                continue
            yield Reference(at, num, code, units)


def _agrees(noun: str, ending: str) -> bool:
    """In "le montant de la taxe mentionnée" the article names the tax, not the amount."""
    return ending[1:].startswith("e") == (noun in ("limite", "durée"))
