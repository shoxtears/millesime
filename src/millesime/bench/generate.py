"""Build benchmark candidates: gold from the split table by program, wording from a model.

A model sees the gold record only after it is complete and returns nothing but a sentence,
which is checked by program before it becomes a question.
"""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from collections.abc import Collection, Sequence
from datetime import date
from functools import cached_property
from pathlib import Path

from pydantic import BaseModel, JsonValue, ValidationError

from millesime.article_text import article_lines, article_text
from millesime.bench.date_phrases import (
    DatePhrase,
    explicit_phrase,
    format_day,
    implicit_phrase_sets,
    pick,
)
from millesime.bench.eligibility import Change, Screening, Side, screen
from millesime.bench.refusals import ArticleIndex, RefusalDraw, outside_cases, plan_refusals
from millesime.bench.splits import Quotas, SplitRow, SplitTable
from millesime.config import Settings
from millesime.data.corpus import CODE_NAMES, RawVersion, load_versions
from millesime.evals.runs import record_access
from millesime.llm import LLM, LLMRequest, LLMResponse, RecordStore, SpendLedger
from millesime.quantities import (
    Quantity,
    Unit,
    find_quantities,
    normalise,
    parse_quantity,
    same_quantity,
)
from millesime.schema import Action, BenchCase, Category, GoldProposition, GoldQuestion

MODEL = "claude-sonnet-5-6"
STAGE = "bench-wording"
# Thinking counts against the limit, and the ledger reserves all of it.
_MAX_TOKENS = 2000
# Below this many requests a batch is not worth its wait.
_BATCH_FROM = 50

# The order in which categories are produced. Each has its own quota.
GROUPS = (
    "explicit_twin",
    "implicit_date",
    "comparison",
    "refusal",
    "outside_corpus",
    "dateless",
)
_SLOTS: dict[str, tuple[str, ...]] = {
    "explicit_twin": ("{DATE}",),
    "comparison": ("{DATE_1}", "{DATE_2}"),
    "refusal": ("{DATE}",),
    "outside_corpus": ("{DATE}",),
}
_PROMPTS = Path(__file__).parent / "prompts"
_TEMPLATES = {"refusal": "refusal_article", "outside_corpus": "refusal_outside"}
_MASKED_GROUPS = ("explicit_twin", "implicit_date", "comparison", "dateless")
_OPENINGS = (
    "« Quel est … »",
    "« Pour [la situation], quel … »",
    "« Dans le cas de [la situation], quel … »",
    "« Je dois vérifier … »",
    "« Que prévoit le texte … »",
    "« Pouvez-vous m'indiquer … »",
    "« Un de mes clients [situation] : quel … »",
)
# Only for questions that carry a date.
_DATE_FIRST = "the date expression first, then « quel … »"
_REPLY_SCHEMA: dict[str, JsonValue] = {
    "type": "object",
    "properties": {
        "usable": {"type": "boolean"},
        "reason": {"type": "string"},
        "question": {"type": "string"},
    },
    "required": ["usable", "reason", "question"],
    "additionalProperties": False,
}
_UNIT_KINDS = {
    Unit.PERCENT: "a percentage",
    Unit.EUR: "a sum of money",
    Unit.FRF: "a sum of money",
    Unit.YEAR: "a duration in years",
    Unit.MONTH: "a duration in months",
    Unit.DAY: "a duration in days",
    Unit.HOUR: "a number of hours",
}
_EXCERPT_CHARS = 800
_SURROUNDING_CHARS = 1500
# How far a second or third kind of date expression is tried when the first does not fit.
_PHRASE_KINDS = 3
# The pools that are five times their quota are only worded this far.
_RESERVE_GROUPS = ("refusal", "outside_corpus", "dateless")
_RESERVE_TENTHS = 13
_EXAMPLE_DAY = date(1998, 3, 12)


class GoldMismatch(RuntimeError):
    """The split table and the corpus no longer describe the same amounts."""


class Passage(BaseModel, frozen=True):
    """What the model reads about one side: the sentence with its amount masked."""

    version_id: str
    sections: str
    intro: str
    sentence: str
    surrounding: str = ""
    """Whole lines of the version around the sentence, every gold amount masked."""


class Amount(BaseModel, frozen=True):
    value: str
    unit: Unit


class GoldRecord(BaseModel, frozen=True):
    """A case before wording: every gold value, and every question text still empty."""

    group: str
    split: str
    rank: int
    case: BenchCase
    code: str = ""
    passages: tuple[Passage, ...] = ()
    amounts: tuple[Amount, ...] = ()
    """What the question must not state."""
    article_num: str = ""
    excerpt: str = ""
    topic: str = ""
    phrases: tuple[DatePhrase, ...] = ()
    """One per slot, or for an implicit date the expressions the wording may choose from."""
    fallbacks: tuple[tuple[DatePhrase, ...], ...] = ()
    """For an implicit date, the expressions of further kinds, should none of `phrases` fit."""
    skipped: None = None


class Skipped(BaseModel, frozen=True):
    """A ranked row that cannot carry a case, kept so that the report can count it."""

    group: str
    split: str
    rank: int
    cid: str
    skipped: str


class Wording(BaseModel, frozen=True):
    usable: bool
    reason: str
    question: str


class Candidate(BaseModel, frozen=True):
    split: str
    group: str
    rank: int
    request_key: str | None = None
    gold: GoldRecord | None = None
    wording: Wording | None = None
    case: BenchCase | None = None
    rejected: str | None = None
    attempt: int = 1
    """1 for the first wording of a case, 2 for the one it gets if that one fails."""
    first_fault: str = ""
    """What was wrong with the first wording, on a second one."""


class Failure(BaseModel, frozen=True):
    """A case whose first wording failed validation: what a second one is told."""

    case_id: str
    fault: str
    questions: tuple[str, ...]
    rivals: tuple[str, ...] = ()
    """Passages a vendor took to answer the question as well."""


class Source:
    """The corpus and the protocol commit, with the costly derived views built once."""

    def __init__(
        self,
        versions: Sequence[RawVersion],
        protocol_commit: str,
        *,
        fiscal_cids: Collection[str] | None = None,
    ) -> None:
        self._versions = versions
        self._by_id = {v.version_id: v for v in versions}
        self._commit = protocol_commit
        self._fiscal_cids = fiscal_cids

    def seed(self, purpose: str) -> str:
        return hashlib.sha256(f"{self._commit}:{purpose}".encode()).hexdigest()

    def version(self, version_id: str) -> RawVersion:
        return self._by_id[version_id]

    @cached_property
    def index(self) -> ArticleIndex:
        return ArticleIndex(self._versions)

    @cached_property
    def _screening(self) -> Screening:
        return screen(self._versions, fiscal_cids=self._fiscal_cids)

    @cached_property
    def changes(self) -> dict[str, list[Change]]:
        return _by_cid(self._screening.changes)

    @cached_property
    def replaced_changes(self) -> dict[str, list[Change]]:
        return _by_cid(self._screening.replaced_changes)


def _by_cid(changes: Sequence[Change]) -> dict[str, list[Change]]:
    grouped: dict[str, list[Change]] = {}
    for change in changes:
        grouped.setdefault(change.cid, []).append(change)
    return grouped


# Gold


def build_gold(row: SplitRow, source: Source, refusal: RefusalDraw | None = None) -> GoldRecord:
    """The gold of one row of the split table. No model is involved.

    `refusal` is the planned kind and date of a refusal row; without it the row is planned
    alone.
    """
    case_id = f"{row.split}-{row.category}-{row.rank:04d}"
    if row.category == "refusal":
        draw = refusal or plan_refusals([row], source.index, source.seed("refusal_date")).get(
            row.cid
        )
        if draw is None:
            raise GoldMismatch(f"{row.cid} cannot carry a refusal")
        return _named_refusal(row, source, case_id, draw)
    if row.category == "dateless":
        found = source.replaced_changes.get(row.cid)
        if not found:
            raise GoldMismatch(f"{row.cid} has no replaced amount")
        change = found[pick(source.seed("dateless_change"), row.cid, len(found))]
        case = _case(row, case_id, "dateless", [_question(case_id, 1, "ask")])
        return _record(row, case, source, [change.old, change.new])
    return _answerable(row, source, case_id)


def _answerable(row: SplitRow, source: Source, case_id: str) -> GoldRecord:
    change = _drawn_change(row, source)
    assert row.old_date is not None
    assert row.new_date is not None
    dated = [(change.old, row.old_date), (change.new, row.new_date)]
    seed = hashlib.sha256(f"{source.seed('phrase')}:{case_id}".encode()).hexdigest()

    fallbacks: list[tuple[DatePhrase, ...]] = []
    if row.category == "implicit_date":
        dated = [dated[pick(source.seed("side"), row.cid, 2)]]
        ((side, on),) = dated
        phrases, *fallbacks = implicit_phrase_sets(
            on, seed, avoid=_quantities([_amount(side)]), kinds=_PHRASE_KINDS
        )
    else:
        phrases = tuple(explicit_phrase(on, seed) for _, on in dated)

    propositions = [_proposition(change.cid, side, on, source) for side, on in dated]
    if row.category == "explicit_twin":
        category: Category = "explicit_twin"
        questions = [_question(case_id, n, "answer", p) for n, p in enumerate(propositions, 1)]
    else:
        category = "comparison" if row.category == "comparison" else "implicit_date"
        questions = [_question(case_id, 1, "answer", *propositions)]
    case = _case(row, case_id, category, questions)
    record = _record(
        row, case, source, [side for side, _ in dated], phrases, both=(change.old, change.new)
    )
    return record.model_copy(update={"fallbacks": tuple(fallbacks)})


def _drawn_change(row: SplitRow, source: Source) -> Change:
    found = source.changes.get(row.cid, [])
    if row.change_index is not None and row.change_index < len(found):
        change = found[row.change_index]
        if (change.old.version_id, change.new.version_id) == (row.old_version, row.new_version):
            return change
    raise GoldMismatch(f"{row.cid}: the change in the split table is not in the corpus")


def _amount(side: Side) -> Amount:
    return Amount(value=side.value, unit=side.unit)


def _quantities(amounts: Sequence[Amount]) -> list[Quantity]:
    read = [parse_quantity(a.value, a.unit.value) for a in amounts]
    return [quantity for quantity in read if quantity is not None]


def _masked(side: Side) -> str:
    wanted = parse_quantity(side.value, side.unit.value)
    found = [
        q for q in find_quantities(side.span) if wanted is not None and same_quantity(wanted, q)
    ]
    if not found:
        # No value in the message: it may be the answer to a test question.
        raise GoldMismatch(f"{side.version_id}: the amount is not in the span")
    text = side.span
    for quantity in reversed(found):
        text = f"{text[: quantity.start]}[MONTANT]{text[quantity.end :]}"
    return text


def _surrounding(version: RawVersion, side: Side, gold: Sequence[Quantity]) -> str:
    """The lines of the sentence and as many around them as fit, nearest first."""
    text = article_text(version.html, version.text)
    lines = article_lines(version.html, version.text)
    held = [n for n, (a, b) in enumerate(lines) if a < side.span_end and b > side.span_start]
    first, last = held[0], held[-1]
    if lines[last][1] - lines[first][0] > _SURROUNDING_CHARS:
        # A table row or a paragraph longer than the limit: cut around the sentence.
        start = max(lines[first][0], side.span_start - _SURROUNDING_CHARS // 2)
        return _without_amounts(text[start : start + _SURROUNDING_CHARS], gold)
    while True:
        grown = False
        if first and lines[last][1] - lines[first - 1][0] <= _SURROUNDING_CHARS:
            first, grown = first - 1, True
        if last + 1 < len(lines) and lines[last + 1][1] - lines[first][0] <= _SURROUNDING_CHARS:
            last, grown = last + 1, True
        if not grown:
            whole = "\n".join(text[a:b] for a, b in lines[first : last + 1])
            return _without_amounts(whole, gold)


def _proposition(cid: str, side: Side, on: date, source: Source) -> GoldProposition:
    version = source.version(side.version_id)
    if article_text(version.html, version.text)[side.span_start : side.span_end] != side.span:
        raise GoldMismatch(f"{side.version_id}: the span is not at its offsets")
    return GoldProposition(
        on=on,
        cid=cid,
        version_id=side.version_id,
        subject=_masked(side),
        condition=side.context,
        value=side.value,
        unit=side.unit,
        span=side.span,
        span_start=side.span_start,
        span_end=side.span_end,
    )


def _question(
    case_id: str, number: int, action: Action, *propositions: GoldProposition
) -> GoldQuestion:
    return GoldQuestion(
        question_id=f"{case_id}-{number}", prompt="", action=action, propositions=propositions
    )


def _case(
    row: SplitRow,
    case_id: str,
    category: Category,
    questions: Sequence[GoldQuestion],
    **notes: str,
) -> BenchCase:
    # The strata of the split table, so that results can be reported by them.
    if row.clean is not None:
        notes["clean"] = "true" if row.clean else "false"
    if row.refusal_kind:
        notes.setdefault("refusal_kind", row.refusal_kind)
    if row.change_kind:
        notes["change_kind"] = row.change_kind
    return BenchCase(
        case_id=case_id, category=category, cid=row.cid, questions=tuple(questions), notes=notes
    )


def _record(
    row: SplitRow,
    case: BenchCase,
    source: Source,
    sides: Sequence[Side],
    phrases: tuple[DatePhrase, ...] = (),
    *,
    both: Sequence[Side] = (),
) -> GoldRecord:
    """`both` are the two sides of the change, where `sides` holds only one of them."""
    gold = _quantities([_amount(side) for side in (both or sides)])
    passages = tuple(
        Passage(
            version_id=side.version_id,
            sections=source.version(side.version_id).section_path,
            intro=side.context,
            sentence=_masked(side),
            surrounding=_surrounding(source.version(side.version_id), side, gold),
        )
        for side in sides
    )
    return GoldRecord(
        group=row.category,
        split=row.split,
        rank=row.rank,
        case=case,
        code=CODE_NAMES[row.code_id],
        passages=passages,
        amounts=tuple(_amount(side) for side in sides),
        phrases=phrases,
    )


def _named_refusal(row: SplitRow, source: Source, case_id: str, draw: RefusalDraw) -> GoldRecord:
    """The topic comes from the fullest version, since a last one may only say "abrogé"."""
    versions = [source.version(i.version_id) for i in source.index.intervals(row.code_id, row.num)]
    text, version = max(
        ((article_text(v.html, v.text), v) for v in versions), key=lambda pair: len(pair[0])
    )
    case = _case(row, case_id, "refusal", [_question(case_id, 1, "refuse")], refusal_kind=draw.kind)
    seed = hashlib.sha256(f"{source.seed('phrase')}:{case_id}".encode()).hexdigest()
    return GoldRecord(
        group="refusal",
        split=row.split,
        rank=row.rank,
        case=case,
        code=CODE_NAMES[row.code_id],
        passages=(
            Passage(
                version_id=version.version_id,
                sections=version.section_path,
                intro="",
                sentence="",
            ),
        ),
        article_num=row.num,
        excerpt=text[:_EXCERPT_CHARS],
        phrases=(explicit_phrase(draw.on, seed),),
    )


def _outside(split: str, quotas: Quotas, source: Source) -> list[GoldRecord]:
    weights = {name: quotas.of(name).outside_corpus for name in ("dev", "calibration", "test")}
    records: list[GoldRecord] = []
    for item in outside_cases(split, weights, source.seed("outside_corpus")):
        case_id = f"{split}-outside_corpus-{item.rank:04d}"
        case = BenchCase(
            case_id=case_id,
            category="refusal",
            cid=None,
            questions=(_question(case_id, 1, "refuse"),),
            notes={"refusal_kind": "b"},
        )
        seed = hashlib.sha256(f"{source.seed('phrase')}:{case_id}".encode()).hexdigest()
        records.append(
            GoldRecord(
                group="outside_corpus",
                split=split,
                rank=item.rank,
                case=case,
                topic=item.topic,
                phrases=(explicit_phrase(item.on, seed),),
            )
        )
    return records


def candidate_records(
    table: SplitTable,
    source: Source,
    split: str,
    *,
    limit: int | None,
    per_category: bool,
    needed: bool = False,
) -> list[GoldRecord | Skipped]:
    """The first ranks of each category, or with a total limit the first ranks across them."""
    pools: dict[str, list[SplitRow]] = {
        group: sorted(
            (r for r in table.rows if r.split == split and r.category == group),
            key=lambda r: r.rank,
        )
        for group in GROUPS
    }
    outside = _outside(split, table.quotas, source)
    ranked = sorted(
        [(row.rank, GROUPS.index(row.category), row) for pool in pools.values() for row in pool]
        + [(record.rank, GROUPS.index(record.group), record) for record in outside],
        key=lambda item: item[:2],
    )
    if per_category:
        chosen = sorted(
            (item for item in ranked if limit is None or item[0] <= limit),
            key=lambda item: (item[1], item[0]),
        )
    else:
        chosen = ranked[:limit]
    if needed:
        # 1.3 times the quota, rounded up.
        caps = {
            group: (getattr(table.quotas.of(split), group) * _RESERVE_TENTHS + 9) // 10
            for group in _RESERVE_GROUPS
        }
        chosen = [item for item in chosen if item[0] <= caps.get(GROUPS[item[1]], item[0])]

    refusal_rows = [
        item for _, _, item in chosen if isinstance(item, SplitRow) and item.category == "refusal"
    ]
    draws = (
        plan_refusals(refusal_rows, source.index, source.seed("refusal_date"))
        if refusal_rows
        else {}
    )

    records: list[GoldRecord | Skipped] = []
    for _, _, item in chosen:
        if isinstance(item, GoldRecord):
            records.append(item)
        elif item.category == "refusal" and item.cid not in draws:
            records.append(
                Skipped(
                    group=item.category,
                    split=split,
                    rank=item.rank,
                    cid=item.cid,
                    skipped="no_refusal_kind",
                )
            )
        else:
            records.append(build_gold(item, source, draws.get(item.cid)))
    return records


# Wording


def wording_request(record: GoldRecord, source: Source) -> LLMRequest:
    return _request(record)


def _request(record: GoldRecord, *after: str) -> LLMRequest:
    template = _TEMPLATES.get(record.group, record.group)
    names = [template, *(["masked_common"] if record.group in _MASKED_GROUPS else [])]
    blocks = [(_PROMPTS / f"{name}.txt").read_text("utf-8").strip() for name in names]
    blocks += [_material(record), *after]
    return LLMRequest(
        model=MODEL,
        system=(_PROMPTS / "system.txt").read_text("utf-8").strip(),
        prompt="\n\n".join(blocks),
        max_tokens=_MAX_TOKENS,
        effort="low",
        json_schema=_REPLY_SCHEMA,
        stage=STAGE,
    )


def _material(record: GoldRecord) -> str:
    lines: list[str] = []
    if record.topic:
        lines.append(f"Topic: {record.topic}")
    elif record.article_num:
        lines += [
            f"Article to name: article {record.article_num}",
            f"Code: {_code_in_french(record.code)}",
            f"Section titles: {record.passages[0].sections}",
            f"Excerpt: {record.excerpt}",
        ]
    else:
        lines.append(f"Code: {record.code}")
        # Two versions that differ only in the amount read alike and are shown once.
        passages = list(
            {(p.sections, p.intro, p.sentence, p.surrounding): p for p in record.passages}.values()
        )
        for label, passage in zip("AB", passages, strict=False):
            if len(passages) > 1:
                lines.append(f"Version {label}")
            lines += [
                f"Section titles: {passage.sections}",
                f"Introductory lines: {passage.intro or '(none)'}",
                f"Sentence: {passage.sentence}",
            ]
            if passage.surrounding:
                lines.append(f"Surrounding text:\n{passage.surrounding}")
        kinds = dict.fromkeys(_UNIT_KINDS[a.unit] for a in record.amounts)
        lines.append(f"Kind of unit: {' or '.join(kinds)}")

    openings = _OPENINGS
    if record.group == "implicit_date":
        lines.append("Date expressions to choose from:")
        lines += [f"- {phrase.text}" for phrase in record.phrases]
    elif record.phrases:
        # The real date is withheld, so that the model cannot write it outside the slot.
        first = record.phrases[0]
        example = first.text.replace(format_day(first.date), format_day(_EXAMPLE_DAY))
        lines.append(f"Example of the expression that replaces a slot: {example}")
    if record.phrases:
        openings = (*_OPENINGS, _DATE_FIRST)
    opening = openings[pick(record.case.case_id, "opening", len(openings))]
    lines.append(f"Opening: {opening}")
    return "\n".join(lines)


def _code_in_french(code: str) -> str:
    if code == "LPF":
        return "livre des procédures fiscales"
    if code.startswith("CGI annexe"):
        return f"{code.removeprefix('CGI ')} au CGI"
    return code


# Checks on the wording

_SUFFIX = r"(?:bis|ter|quater|quinquies|sexies|septies|octies|nonies|\w*decies|\w*vicies)"
_ARTICLE_REFERENCE = re.compile(
    r"\b(?:articles?|art\.)\s*(?:[LRDA]\.?\s*)?\*?\d"
    r"|(?-i:\b[LRDA]\.\s?\d)"
    rf"|\b\d+\s+{_SUFFIX}\b"
    r"|\bCGI\b|\bLPF\b|code général des impôts|livre des procédures"
    r"|\bannexe\s+(?:I|II|III|IV)\b"
    r"|\b(?:loi|ordonnance|décret|arrêté)s?\s+(?:n[°o]|du\s+\d|de finances)"
    r"|\d ?° (?:du|de l)"
    r"|(?-i:\b(?:au|du) [IVX]+\b)",
    re.IGNORECASE,
)
_MONTHS = "janvier|février|mars|avril|mai|juin|juillet|août|septembre|octobre|novembre|décembre"
_OTHER_DATE = re.compile(
    rf"\b(?:1er|\d{{1,2}})\s+(?:{_MONTHS})\s+\d{{4}}"
    r"|\b\d{1,2}/\d{1,2}/\d{2,4}\b|\b\d{4}-\d\d-\d\d\b"
    rf"|\b(?:{_MONTHS})\s+(?:19|20)\d\d"
    r"|(?<!\d )\b(?:19|20)\d\d\b(?!\s*(?:F\b|francs|€|euros|habitants|hectares|hectolitres"
    r"|kilogrammes|kg|tonnes|mètres|m2|cm3|km|litres))",
    re.IGNORECASE,
)
_TIME_HINT = re.compile(
    r"\b(?:actuellement|actuel(?:le)?s?|à l'époque|aujourd'hui|à ce jour|désormais|à présent"
    r"|maintenant|cette année|l'année en cours|récemment|en ce moment)\b",
    re.IGNORECASE,
)
# What `_fault` answers: the generator's rejections that a second wording can repair.
SCRIPT_REJECTIONS = frozenset(
    {
        "date_expression",
        "other_date",
        "time_hint",
        "article_not_named",
        "article_reference",
        "gold_amount",
        "copies_text",
        "too_long",
    }
)
_YEAR_OF_THE_RULE = ("l'année en cours", "cette année")
_DATELESS_HINT = re.compile(r"\ben vigueur\b|\{", re.IGNORECASE)
_SECOND_SENTENCE = re.compile(r"[.?!](?=\s+[A-ZÀÂÉÈÊÎÔÇ])")
_MAX_QUESTION_CHARS = 600
_COPIED_WORDS = 15


def states_a_date(text: str) -> bool:
    """A year, a month of a year or a full date. "le 15 octobre" alone recurs: it is a rule."""
    return _OTHER_DATE.search(text) is not None


def _strip_phrases(question: str, record: GoldRecord) -> str | None:
    """The question without its slots or date expression, or None if they are not as asked."""
    braces = re.findall(r"\{[^{}]*\}", question)
    if record.group == "implicit_date":
        # An expression that starts with a digit has one form, not two.
        forms = dict.fromkeys(
            form for p in record.phrases for form in (p.text, p.text[0].upper() + p.text[1:])
        )
        present = [form for form in forms if form in question]
        if braces or len(present) != 1 or question.count(present[0]) != 1:
            return None
        return question.replace(present[0], " ")
    if sorted(braces) != sorted(_SLOTS.get(record.group, ())):
        return None
    for slot in braces:
        question = question.replace(slot, " ")
    return question


def _names_article(question: str, record: GoldRecord) -> str | None:
    """The question without the reference it was asked to make, or None if it is missing."""
    number = re.compile(
        rf"(?:\barticle\s+)?(?<![\w-]){re.escape(record.article_num)}(?![\w-])"
        # "101 bis" and "101 A" are other articles than "101".
        rf"(?!\s+(?:{_SUFFIX}\b|(?-i:(?!CGI|LPF)[A-Z]{{1,3}}\b)))",
        re.IGNORECASE,
    )
    if record.code == "LPF":
        codes = [r"\bLPF\b|livre des procédures fiscales"]
    else:
        codes = [r"\bCGI\b|code général des impôts"]
        if record.code != "CGI":
            codes.insert(0, rf"\bannexe {record.code.split()[-1]}\b")
    if not number.search(question) or not all(re.search(c, question) for c in codes):
        return None
    for pattern in (number.pattern, *codes):
        question = re.sub(pattern, " ", question, flags=re.IGNORECASE)
    return question


def _copies(body: str, record: GoldRecord) -> bool:
    def words(text: str) -> list[str]:
        return re.findall(r"\w+", text.lower())

    sources = [" ".join(words(f"{p.intro} {p.sentence}")) for p in record.passages]
    sources += [" ".join(words(p.surrounding)) for p in record.passages]
    sources.append(" ".join(words(record.excerpt)))
    asked = words(body)
    return any(
        f" {' '.join(asked[i : i + _COPIED_WORDS])} " in f" {text} "
        for i in range(len(asked) - _COPIED_WORDS + 1)
        for text in sources
    )


def _hints_time(body: str, record: GoldRecord) -> bool:
    """Words about the current year are part of the rule when the source itself says them."""

    def plain(text: str) -> str:
        return text.replace("\N{RIGHT SINGLE QUOTATION MARK}", "'").lower()

    source = plain(" ".join(f"{p.intro} {p.sentence}" for p in record.passages))
    return any(
        found not in _YEAR_OF_THE_RULE or found not in source
        for found in _TIME_HINT.findall(plain(body))
    )


def _fault(question: str, record: GoldRecord) -> str | None:
    body = _strip_phrases(question, record)
    if body is None or (record.group == "dateless" and "{" in question):
        return "date_expression"
    if states_a_date(body):
        return "other_date"
    if _hints_time(body, record) or (record.group == "dateless" and _DATELESS_HINT.search(body)):
        return "time_hint"
    if record.article_num:
        unnamed = _names_article(body, record)
        if unnamed is None:
            return "article_not_named"
        body = unnamed
    if _ARTICLE_REFERENCE.search(body):
        return "article_reference"
    gold = _quantities(record.amounts)
    if any(same_quantity(found, wanted) for found in find_quantities(body) for wanted in gold):
        return "gold_amount"
    if _copies(body, record):
        return "copies_text"
    if len(question) > _MAX_QUESTION_CHARS or len(_SECOND_SENTENCE.findall(question)) > 1:
        return "too_long"
    return None


def _rendered(question: str, record: GoldRecord, attempt: int) -> BenchCase:
    """The case with its question texts filled in."""
    texts: list[str] = []
    for position in range(len(record.case.questions)):
        text = question
        if record.group == "explicit_twin":
            text = text.replace("{DATE}", record.phrases[position].text)
        elif record.group != "implicit_date":
            for slot, phrase in zip(_SLOTS.get(record.group, ()), record.phrases, strict=False):
                text = text.replace(slot, phrase.text)
        texts.append(text[0].upper() + text[1:])
    questions = tuple(
        q.model_copy(update={"prompt": text})
        for q, text in zip(record.case.questions, texts, strict=True)
    )
    notes = record.case.notes | {"template": question, "wording": str(attempt)}
    if record.group == "implicit_date":
        notes["date_kind"] = record.phrases[0].kind
    return record.case.model_copy(update={"questions": questions, "notes": notes})


def _checked(
    record: GoldRecord, key: str, response: LLMResponse, attempt: int = 1, first_fault: str = ""
) -> Candidate:
    candidate = Candidate(
        split=record.split,
        group=record.group,
        rank=record.rank,
        request_key=key,
        gold=record,
        attempt=attempt,
        first_fault=first_fault,
    )
    if response.stop_reason != "end_turn":
        return candidate.model_copy(update={"rejected": f"stop_reason:{response.stop_reason}"})
    try:
        wording = Wording.model_validate_json(response.text)
    except ValidationError:
        return candidate.model_copy(update={"rejected": "invalid_reply"})
    question = normalise(wording.question)
    if not wording.usable:
        rejected = "unusable"
    elif not question:
        rejected = "invalid_reply"
    else:
        rejected = _fault(question, record)
    case = None if rejected else _rendered(question, record, attempt)
    return candidate.model_copy(update={"wording": wording, "rejected": rejected, "case": case})


def generate(records: Sequence[GoldRecord], llm: LLM, source: Source) -> list[Candidate]:
    # Retries go the way of the first send: at full price they would cost twice as much.
    batch = len(records) >= _BATCH_FROM
    candidates = _worded(records, llm, source, batch)
    # An expression that does not fit the subject is no fault of the case: try another kind.
    while again := [
        (n, c.gold)
        for n, c in enumerate(candidates)
        if c.rejected == "unusable" and c.gold is not None and c.gold.fallbacks
    ]:
        records = [
            gold.model_copy(update={"phrases": gold.fallbacks[0], "fallbacks": gold.fallbacks[1:]})
            for _, gold in again
        ]
        for (n, _), candidate in zip(again, _worded(records, llm, source, batch), strict=True):
            candidates[n] = candidate
    return candidates


def _worded(
    records: Sequence[GoldRecord], llm: LLM, source: Source, batch: bool
) -> list[Candidate]:
    requests = [wording_request(record, source) for record in records]
    responses = llm.batch(requests) if batch else llm.map(requests)
    return [
        _checked(record, request.key(), response)
        for record, request, response in zip(records, requests, responses, strict=True)
    ]


def _send(llm: LLM, requests: list[LLMRequest]) -> list[LLMResponse]:
    send = llm.batch if len(requests) >= _BATCH_FROM else llm.map
    return send(requests)


# A second wording

_TOO_UNCLEAR = (
    "A reader who had the text of the provision could not give what was asked from the question."
)
_PROBLEMS = {
    "date_expression": "The date slot or date expression was not written exactly as asked.",
    "date_words": "The date slot or date expression was not written exactly as asked.",
    "other_date": "The question contained a date or a year of its own.",
    "dateless_has_date": "The question contained a date, and this one must give none.",
    "time_hint": "The question contained a word that places it in time.",
    "article_not_named": "The question did not name the article by its number and code.",
    "article_reference": "The question referred to an article, a code or a paragraph.",
    "law_number": "The question gave the number of a law or decree.",
    "gold_amount": "The question stated an amount that answers it.",
    "copies_text": "The question copied a long passage of the source word for word.",
    "too_long": "The question was too long or had too many sentences.",
    "twin_differs": "The two dated questions did not differ in their date alone.",
    "not_gold": _TOO_UNCLEAR,
    "rival_same_amount": "Another provision also answers the question, with the same figure.",
    "rival_other_amount": "Another provision also answers the question, with another figure.",
    "rival_gold_not_named": "A reader did not recognise the provision as answering the question.",
}
_NOT_SEEN_DATELESS = "A reader did not see that the answer to the question depends on the date."


def failures_path(directory: Path, split: str) -> Path:
    return directory / f"failures-{split}.jsonl"


def _pending(directory: Path, split: str, limit: int | None) -> list[tuple[Candidate, Failure]]:
    """The listed failures that have had no second wording yet, with their first one."""
    candidates = _read_lines(Candidate, directory / f"{split}.jsonl")
    by_case = {c.gold.case.case_id: c for c in candidates if c.gold is not None}
    reworded = {c.gold.case.case_id for c in candidates if c.gold is not None and c.attempt > 1}
    failures = _read_lines(Failure, failures_path(directory, split))
    return [(by_case[f.case_id], f) for f in failures if f.case_id not in reworded][:limit]


def _read_lines[Line: BaseModel](kind: type[Line], path: Path) -> list[Line]:
    # split on bytes, not splitlines(): a question may contain U+2028.
    return [kind.model_validate_json(line) for line in path.read_bytes().split(b"\n") if line]


def _rewrite_request(candidate: Candidate, failure: Failure) -> LLMRequest:
    record, wording = candidate.gold, candidate.wording
    if record is None or wording is None:
        raise ValueError(f"{failure.case_id} was never worded")
    kind = failure.fault.split(":", 1)[-1]
    dateless = kind == "not_gold" and record.group == "dateless"
    blocks = [
        (_PROMPTS / "rewrite.txt").read_text("utf-8").strip(),
        f"First question: {normalise(wording.question)}\n"
        f"Problem: {_NOT_SEEN_DATELESS if dateless else _PROBLEMS[kind]}",
    ]
    if failure.rivals:
        gold = _quantities(record.amounts)
        blocks.append((_PROMPTS / "rewrite_rivals.txt").read_text("utf-8").strip())
        blocks += [
            f"Other provision {n}: {_without_amounts(passage, gold)}"
            for n, passage in enumerate(failure.rivals, start=1)
        ]
    return _request(record, *blocks)


def _without_amounts(text: str, gold: Sequence[Quantity]) -> str:
    for found in reversed(find_quantities(text)):
        if any(same_quantity(found, wanted) for wanted in gold):
            text = f"{text[: found.start]}[MONTANT]{text[found.end :]}"
    return text


def rewrite_requests(directory: Path, split: str, limit: int | None = None) -> list[LLMRequest]:
    return [_rewrite_request(c, f) for c, f in _pending(directory, split, limit)]


def rewrite_run(
    directory: Path,
    split: str,
    llm: LLM | None,
    *,
    limit: int | None = None,
    root: Path = Path("."),
) -> None:
    """Append a second wording for each listed failure. Without `llm`, send and write nothing."""
    pending = _pending(directory, split, limit)
    requests = rewrite_requests(directory, split, limit)
    if llm is None:
        if split == "dev":
            for (_, failure), request in zip(pending, requests, strict=True):
                print(f"=== {failure.case_id}\n{request.system}\n\n{request.prompt}\n")
        for fault, count in sorted(Counter(f.fault for _, f in pending).items()):
            print(f"{fault} {count}")
        print(f"requests {len(requests)}")
        return
    if split == "test":
        record_access("wording rewrite", "test", root=root)
    added: list[Candidate] = []
    responses = _send(llm, requests)
    for (first, failure), request, response in zip(pending, requests, responses, strict=True):
        assert first.gold is not None
        added.append(_checked(first.gold, request.key(), response, 2, failure.fault))
    path = directory / f"{split}.jsonl"
    partial = path.with_name(f"{path.name}.part")
    partial.write_bytes(
        path.read_bytes() + "".join(f"{c.model_dump_json()}\n" for c in added).encode()
    )
    partial.replace(path)
    _print_counts(added)


def _print_counts(candidates: Sequence[Candidate]) -> None:
    counts = Counter((c.group, c.rejected or "kept") for c in candidates)
    for (group, outcome), count in sorted(counts.items()):
        print(f"{group} {outcome} {count}")


# Command line


def candidates_dir(split: str, settings: Settings) -> Path:
    """Only dev is written where development reads; the other splits stay out of the tree."""
    if split == "dev":
        return Path("data/bench/candidates")
    return settings.local_dir / "bench" / "candidates"


def read_table(directory: Path) -> SplitTable:
    manifest = json.loads((directory / "manifest.json").read_text("utf-8"))
    with (directory / "articles.csv").open(encoding="utf-8", newline="") as file:
        rows = [
            SplitRow.model_validate({k: v for k, v in r.items() if v or k == "category"})
            for r in csv.DictReader(file)
        ]
    return SplitTable(
        protocol_commit=manifest["protocol_commit"],
        seeds=manifest["seeds"],
        quotas=Quotas.model_validate(manifest["quotas"]),
        rows=tuple(rows),
    )


def main_run(
    table: SplitTable,
    source: Source,
    llm: LLM,
    split: str,
    *,
    limit: int | None,
    per_category: bool,
    out_dir: Path,
    root: Path = Path("."),
    needed: bool = False,
) -> Path:
    if split == "test":
        # Logged before the first request, so that an interrupted run is on record too.
        record_access("wording generation", "test", root=root)
    records = candidate_records(
        table, source, split, limit=limit, per_category=per_category, needed=needed
    )
    worded = iter(generate([r for r in records if isinstance(r, GoldRecord)], llm, source))
    candidates = [
        next(worded)
        if isinstance(r, GoldRecord)
        else Candidate(split=split, group=r.group, rank=r.rank, rejected=r.skipped)
        for r in records
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{split}.jsonl"
    path.write_text("".join(f"{c.model_dump_json()}\n" for c in candidates), "utf-8")
    _print_counts(candidates)
    return path


def _live_llm(settings: Settings) -> LLM:
    return LLM(
        mode="live",
        ledger=SpendLedger(settings.local_dir / "spend.sqlite"),
        records=RecordStore(settings.local_dir / "records.sqlite", settings.recordings_dir),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Word the candidates of one split.")
    parser.add_argument("--split", required=True, choices=("dev", "calibration", "test"))
    parser.add_argument("--limit", type=int, help="candidates in all, or per category")
    parser.add_argument("--per-category", action="store_true")
    parser.add_argument(
        "--needed",
        action="store_true",
        help="stop refusal, outside and dateless pools at 1.3 times their quota",
    )
    parser.add_argument("--dry-run", action="store_true", help="print the prompts, send nothing")
    parser.add_argument(
        "--rewrite", action="store_true", help="a second wording for the cases that failed"
    )
    args = parser.parse_args()
    split: str = args.split
    limit: int | None = args.limit
    per_category: bool = args.per_category
    dry_run: bool = args.dry_run
    needed: bool = args.needed

    settings = Settings.load()
    if args.rewrite:
        llm = None if dry_run else _live_llm(settings)
        rewrite_run(candidates_dir(split, settings), split, llm, limit=limit)
        return
    table = read_table(Path("data/splits"))
    source = Source(load_versions(settings.data_dir), table.protocol_commit)
    if dry_run and split != "dev":
        parser.error("--dry-run prints questions' material and is for dev only")
    if dry_run:
        for record in candidate_records(
            table, source, split, limit=limit, per_category=per_category, needed=needed
        ):
            if isinstance(record, GoldRecord):
                request = wording_request(record, source)
                print(f"=== {record.case.case_id}\n{request.system}\n\n{request.prompt}\n")
        return
    main_run(
        table,
        source,
        _live_llm(settings),
        split,
        limit=limit,
        per_category=per_category,
        out_dir=candidates_dir(split, settings),
        needed=needed,
    )


if __name__ == "__main__":
    main()
