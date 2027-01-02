"""An article on a date, the reason when there is none, and whether a claim about it stands."""

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import date
from typing import Literal, Protocol

from pydantic import BaseModel

from millesime.answer.standing import Stand, standing
from millesime.answer.verifier import Versions
from millesime.data.corpus import CODE_NAMES
from millesime.dates import past_horizon
from millesime.quantities import Unit, normalise, parse_quantity
from millesime.store.query import ArticleVersion, Store

Reason = Literal["unknown_article", "not_yet_created", "ended", "gap_in_corpus"]
Verdict = Literal["stands", "rejected", "cannot_judge"]
_FIRST_WORDS = 25
# "101,300" and "101.300": a hundred thousand and some to one reader, a decimal to another.
_TWO_READINGS = re.compile(r"([1-9]\d{0,2})([.,])(\d{3})(?![.,]?\d)")
DOES_NOT_JUDGE = (
    "Not judged: whether the amount answers the question, whether the article is the right one, "
    "and its conditions, exceptions and transitional rules."
)


class NoArticle(Exception):
    def __init__(self, reason: Reason, message: str) -> None:
        super().__init__(message)
        self.reason: Reason = reason
        self.message = message


def horizon_notice(dates: Sequence[date], horizon: date) -> str:
    """What to say about the text given for `dates`: "" when the corpus covers them all."""
    beyond = dict.fromkeys(on for on in dates if past_horizon(on, horizon))
    if not beyond:
        return ""
    asked = " and ".join(on.isoformat() for on in beyond)
    return (
        f"The {_corpus_end(horizon)}; this is the text enacted so far for {asked}, "
        "and later laws may change it."
    )


def _corpus_end(horizon: date) -> str:
    return f"corpus ends on {horizon}"


class Period(BaseModel, frozen=True):
    """`valid_to` is the first day the version no longer applies, None while it applies.

    `beyond_corpus` marks a date past the last day the corpus covers, and `notice` says so: the
    date asked for an article, the first day of a period in a timeline.
    """

    version_id: str
    valid_from: date
    valid_to: date | None
    beyond_corpus: bool
    notice: str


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


def article(version: ArticleVersion, on: date, horizon: date) -> Article:
    notice = horizon_notice((on,), horizon)
    return Article(
        beyond_corpus=bool(notice),
        notice=notice,
        cid=version.cid,
        version_id=version.version_id,
        num=version.num,
        code=CODE_NAMES.get(version.code_id, version.code_id),
        valid_from=version.valid_from,
        valid_to=version.valid_to,
        text=version.text,
        nota=version.nota,
    )


def article_at(store: Store, cid: str, on: date, horizon: date) -> Article:
    found = store.in_force(cid, on)
    if found is None:
        raise absence(store.timeline(cid), on, horizon)
    return article(found, on, horizon)


def timeline(store: Store, cid: str, horizon: date) -> Timeline:
    versions = store.timeline(cid)
    if not versions:
        raise absence(versions, date.min, horizon)
    last = versions[-1]
    return Timeline(
        cid=cid,
        num=last.num,
        code=CODE_NAMES.get(last.code_id, last.code_id),
        periods=tuple(_period(v, horizon) for v in versions),
    )


def _period(version: ArticleVersion, horizon: date) -> Period:
    notice = horizon_notice((version.valid_from,), horizon)
    return Period(
        version_id=version.version_id,
        valid_from=version.valid_from,
        valid_to=version.valid_to,
        beyond_corpus=bool(notice),
        notice=notice,
    )


class Numbered(Protocol):
    """What `numbered` reads of `millesime.store.query.Store`."""

    def find(
        self, num: str, on: date | None = None, code_id: str | None = None
    ) -> list[ArticleVersion]: ...


@dataclass(frozen=True, slots=True)
class Candidate:
    """One of the articles that carry the same number on a date."""

    cid: str
    version_id: str
    section_path: str
    valid_from: date
    valid_to: date | None
    first_words: str


class Ambiguous(Exception):
    """A number that means articles with different texts on the date asked."""

    def __init__(self, on: date, found: Sequence[ArticleVersion]) -> None:
        self.on = on
        self.candidates = tuple(
            Candidate(
                cid=v.cid,
                version_id=v.version_id,
                section_path=v.section_path,
                valid_from=v.valid_from,
                valid_to=v.valid_to,
                first_words=" ".join(v.text.split()[:_FIRST_WORDS]),
            )
            for v in found
        )
        self.message = (
            f"{len(found)} articles with different texts carry this number on {on}: "
            "choose one by its article id"
        )
        super().__init__(self.message)


def numbered(
    store: Numbered,
    number: str,
    code_id: str,
    on: date,
    horizon: date,
    cid: str | None = None,
) -> ArticleVersion:
    """The article that carries `number` in one code on a date; `cid` chooses among several.

    Several ids with one and the same text are one answer. Different texts raise `Ambiguous`.
    """

    def chosen(versions: list[ArticleVersion]) -> list[ArticleVersion]:
        return versions if cid is None else [v for v in versions if v.cid == cid]

    found = chosen(store.find(number, on=on, code_id=code_id))
    if not found:
        periods = chosen(store.find(number, code_id=code_id))
        raise absence(sorted(periods, key=lambda v: v.valid_from), on, horizon)
    if len({version.text for version in found}) > 1:
        raise Ambiguous(on, found)
    return found[0]


@dataclass(frozen=True, slots=True)
class ClaimCheck:
    """`version` is the one looked at: None when the article has none that day."""

    quote_found: bool
    amount: Stand
    version: ArticleVersion | None
    doubt: str = ""
    """Why the amount as written cannot be read, when more can be said than that."""

    @property
    def verdict(self) -> Verdict:
        if self.version is None or not self.quote_found or self.amount is Stand.NOT_STATED:
            return "rejected"
        return "cannot_judge" if self.amount is Stand.UNREADABLE else "stands"

    @property
    def reason(self) -> str:
        """Why the claim does not stand; "" when it does."""
        if self.version is None:
            return "the article has no version in force that day"
        found: list[str] = []
        if not self.quote_found:
            found.append("the quote does not stand word for word in the version looked at")
        if self.amount is Stand.NOT_STATED:
            found.append("the amount is not stated in the version looked at")
        if self.amount is Stand.UNREADABLE:
            found.append(
                self.doubt
                or "the amount, or its counterpart in the text, cannot be read for certain"
            )
        return "; ".join(found)


def judge_claim(
    store: Versions, cid: str, on: date, quote: str, value: str, unit: str
) -> ClaimCheck:
    """Whether the quote and the amount stand in the version of the article in force on `on`.

    The quote is compared as the verifier compares it. The amount is looked for in the whole
    version, not in the quote alone.
    """
    found = standing(store, cid, on, value, unit)
    if found.version is None:
        return ClaimCheck(False, found.result, None)
    wanted = normalise(quote)
    return ClaimCheck(bool(wanted) and wanted in found.version.text, found.result, found.version)


def split_amount(amount: str) -> tuple[str, str]:
    """An amount written as one string, as the value and unit `judge_claim` takes.

    The unit is "" when no single one is written, or the number can be read two ways, which
    `judge_claim` reports as unreadable.
    """
    unit = _unit_written(amount)
    if unit is None or _two_readings(amount, unit):
        return amount, ""
    return amount, unit.value


def _unit_written(amount: str) -> Unit | None:
    """The one unit the string writes after its number."""
    units = [unit for unit in Unit if parse_quantity(amount, unit) is not None]
    return units[0] if len(units) == 1 else None


def judge_written_claim(store: Versions, cid: str, on: date, quote: str, amount: str) -> ClaimCheck:
    """`judge_claim` for an amount written as one string."""
    value, unit = split_amount(amount)
    found = judge_claim(store, cid, on, quote, value, unit)
    written = _TWO_READINGS.match(normalise(amount))
    if unit or written is None:
        return found
    whole, mark, last = written.groups()
    doubt = f"{written[0]} can be read two ways: for thousands write {whole} {last}"
    if mark == "." and _unit_written(amount) is Unit.PERCENT:
        doubt += f", for a decimal rate write {whole},{last}"
    return replace(found, doubt=doubt)


def _two_readings(amount: str, unit: Unit) -> bool:
    written = _TWO_READINGS.match(normalise(amount))
    # A rate has no thousands: "1,125 %" is a decimal. With a point it would be read as 1125.
    return written is not None and not (unit is Unit.PERCENT and written[2] == ",")


def absence(periods: Sequence[ArticleVersion], on: date, horizon: date) -> NoArticle:
    """Why no period of `periods` (oldest first) covers `on`."""
    found = _reason(periods, on)
    if not past_horizon(on, horizon):
        return found
    return NoArticle(found.reason, f"{found.message}; the {_corpus_end(horizon)}")


def _reason(periods: Sequence[ArticleVersion], on: date) -> NoArticle:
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
