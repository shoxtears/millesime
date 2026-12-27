"""What disqualifies a training question, checked by script."""

import re

from millesime.quantities import find_quantities
from training.nearcopy import shingles

MAX_COPIED_WORDS = 6
_MAX_CHARS = 400

_REFERENCES = (
    re.compile(r"(?i)\b(?:articles?|art\.)\s*(?:[LRDA]\.?\s*(?:O\.?\s*)?)?\d"),
    re.compile(r"\b[LR]\.?\s?\d{1,4}\b"),
    re.compile(
        r"(?i)\b\d+\s*(?:bis|ter|quater|quinquies|sexies|septies|octies|nonies|\w*decies"
        r"|\w*vicies)\b"
    ),
)
_MONTH = re.compile(
    r"(?i)\b(?:janvier|février|mars|avril|mai|juin|juillet|août|septembre|octobre|novembre"
    r"|décembre)\b"
)
_NUMERIC_DATE = re.compile(r"\b\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}\b")
_YEAR = re.compile(r"(?<!\w)(?<!\d[.,])(?:19|20)\d\d(?!\w)(?![.,]\d)")


def problems(question: str, chunk: str, num: str) -> list[str]:
    """Why the question cannot be used with `chunk`, a passage of article number `num`."""
    if not question.strip():
        return ["empty"]
    found: list[str] = []
    if len(question) > _MAX_CHARS or "\n" in question.strip():
        found.append("too_long")
    amounts = [(q.start, q.end) for q in find_quantities(question)]
    if _names_article(question, num, amounts):
        found.append("article_number")
    if (
        _MONTH.search(question)
        or _NUMERIC_DATE.search(question)
        or any(not _inside(match.start(), amounts) for match in _YEAR.finditer(question))
    ):
        found.append("date")
    run = MAX_COPIED_WORDS + 1
    if shingles(question, run) & shingles(chunk, run):
        found.append("copied")
    return found


def _names_article(question: str, num: str, amounts: list[tuple[int, int]]) -> bool:
    if any(pattern.search(question) for pattern in _REFERENCES):
        return True
    tokens = re.findall(r"[^\W\d_]+|\d+", num)
    # A short bare number is far more often a count than a reference.
    if not tokens or (len(tokens) == 1 and len(tokens[0]) < 3):
        return False
    own = re.compile(r"(?<!\w)" + r"[\s.\-]*".join(map(re.escape, tokens)) + r"(?!\w)")
    return any(not _inside(match.start(), amounts) for match in own.finditer(question))


def _inside(position: int, spans: list[tuple[int, int]]) -> bool:
    return any(start <= position < end for start, end in spans)
