"""The contexts in which a date is known to fix which law applies.

Listing the words that should raise doubt never ends: a purchase, a contract or a letter can be
dated in any sentence. So a date is trusted only in one of the places below.
"""

import re


def _ending(pattern: str) -> re.Pattern[str]:
    return re.compile(rf"(?:{pattern})\Z", re.IGNORECASE)


_APPLIES = _ending(
    r"\b(?:en\s+vigueur|applicables?|appliquée?s?|s'appliqu\w+)\s+"
    r"(?:(?:au|à|le|en|depuis|à\s+la\s+date\s+du|à\s+compter\s+du|à\s+partir\s+du)\s*)?"
)
_EXERCISE = re.compile(r"\bexercices?\s+(?:clos|ouverts?)\b", re.IGNORECASE)
_EXERCISE_BEFORE = _ending(
    rf"{_EXERCISE.pattern}(?:\s+(?:le|en|au|à\s+compter\s+du|au\s+cours\s+de))?\s*"
)
_DEATH = _ending(
    r"\b(?:décès(?:\s+(?:survenu|intervenu))?|décédée?"
    r"|succession(?:\s+(?:est|s'est))?\s+ouverte)\s+(?:le|du|en)\s+"
)
_OPERATION = _ending(
    r"\b(?:acte|vente|cession|donation|bail|apport|mutation)"
    r"(?:\s+(?:de\s+vente|authentique|notarié|a\s+été|est"
    r"|(?:signé|passé|conclu|intervenu|réalisé|enregistré|consenti)e?)){0,3}"
    r"\s+(?:le|du|en)\s+"
)
# What the taxpayer does next: the law asked for is then the one of that later operation.
_SECOND_OPERATION = re.compile(
    r"\b(?:revente|revend\w*|transmission|transmet\w*|sortie|retrait|rachat|rach[eè]t\w*"
    r"|dénouement)\b",
    re.IGNORECASE,
)
_ASKS = re.compile(
    r"\b(?:quel(?:le)?s?|comment|combien|que|quoi|comparez|indiquez|donnez|précisez|calculez)\b"
    r"|\bqu'|-(?:t-)?(?:il|elle|ils|elles|ce|on)\b|\best-ce\b",
    re.IGNORECASE,
)
# Someone did something: the date beside it is that of their story, not of the question.
_NARRATIVE = re.compile(
    r"\b(?:j'ai|nous\s+avons|achète|vend|revend|hérite|reçoit|perçoit|donne|cède|acquiert"
    r"|souscrit|loue|emprunte|investit"
    r"|(?:hérité|ouvert|acquis|reçu|vendu|perçu|détenu|fait|mis|pris|conclu)(?:e?s|e)?"
    r"|(?!(?:appliqué|fixé|prévu|retenu|été|évolué|changé|varié|passé|exonéré|imposé|taxé|âgé"
    r"|salarié|associé|employé|retraité|société|activité|propriété|comité|qualité|durée|année"
    r"|indemnité|entité|marché|côté)(?:es?|s)?\b)\w{2,}é(?:e?s|e)?)(?!\w)",
    re.IGNORECASE,
)
# A clause that is nothing but the date: "Au 1er mars 2009, quel est ...".
_DATE_ALONE = re.compile(
    r"\s*(?:(?:et|puis|mais|ou|pour)\s+)?"
    r"(?:(?:au|à|à\s+la\s+date\s+du|le|en|à\s+compter\s+du|à\s+partir\s+du|depuis"
    r"|jusqu'au)\s+)?",
    re.IGNORECASE,
)
_NOUN_COMPLEMENT = _ending(
    r"(?<!à\sla\sdate\s)(?<!à\scompter\s)(?<!à\spartir\s)(?<!au\scours\s)"
    r"(?:\b(?:du|de)\s+|\bd')"
)
# "au mois de mars" is one date, not the complement of a noun.
_MONTH_OF = re.compile(r"\bmois\s+(?:de\s+|d')\Z", re.IGNORECASE)
_CLAUSE_END = re.compile(r"[,;:.?!](?!\d)")
_SENTENCE_END = re.compile(r"[.?!](?!\d)")


def fixes_the_law(folded: str, start: int, end: int, previous_end: int) -> bool:
    """Whether the date at `start:end` stands where it says which law the question wants.

    `previous_end` is where the date before it ends, so that one date's words are not read again.
    """
    before = folded[:start]
    if _APPLIES.search(before) or _EXERCISE_BEFORE.search(before):
        return True
    if _EXERCISE.search(folded, start, end):
        return True

    clause_start, clause_end = _around(_CLAUSE_END, folded, start, end)
    asks = _ASKS.search(folded, clause_start, clause_end) is not None
    if not asks and _SECOND_OPERATION.search(folded):
        return False
    if _DEATH.search(before) or _OPERATION.search(before):
        return True

    lead = _MONTH_OF.sub("", folded[max(previous_end, clause_start) : start])
    if _NOUN_COMPLEMENT.search(lead):
        return False
    if asks:
        return _NARRATIVE.search(lead) is None
    sentence_start, sentence_end = _around(_SENTENCE_END, folded, start, end)
    return (
        _DATE_ALONE.fullmatch(lead) is not None
        and _NARRATIVE.search(folded, sentence_start, sentence_end) is None
    )


def _around(separator: re.Pattern[str], folded: str, start: int, end: int) -> tuple[int, int]:
    """The bounds of the stretch between separators that holds `start:end`."""
    left = max([0, *(m.end() for m in separator.finditer(folded, 0, start))])
    right = separator.search(folded, end)
    return left, len(folded) if right is None else right.start()
