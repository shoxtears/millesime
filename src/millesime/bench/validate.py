"""Treat the generated candidates as suspect and keep those that survive three checks.

Script checks on the wording, then the gold recomputed from the corpus without the code that
built it, then two vendors who read only the question and the gold text. Candidates are taken
in rank order until the quota of their category is filled; the first failed check is the
recorded reason. Answerable cases then face rival passages, since the scorer counts any other
article as an error. When they fall short, the other categories shrink with them.
Nothing here uses our retriever, agent or verifier.
"""

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from functools import cached_property
from pathlib import Path
from typing import Annotated, Protocol

from pydantic import BaseModel, BeforeValidator, JsonValue, ValidationError

from millesime.article_text import article_lines, article_text
from millesime.bench.codex_cli import CodexClient, CodexItem, Reply, pack
from millesime.bench.generate import (
    GROUPS,
    SCRIPT_REJECTIONS,
    Candidate,
    Failure,
    GoldRecord,
    failures_path,
    states_a_date,
)
from millesime.bench.masking import (
    article_references,
    ask_claude,
    build_codex,
    build_llm,
    claude_request,
    projected_cost,
    protocol_seed,
    replies_dir,
    tokens,
    update_report,
    write_dataset,
)
from millesime.bench.splits import Quotas, SplitQuota
from millesime.config import Settings
from millesime.data.corpus import CODE_NAMES, RawVersion, load_versions
from millesime.evals.runs import record_access
from millesime.llm import LLM, LLMRequest, RecordStore
from millesime.quantities import Quantity, Unit, find_quantities, parse_quantity, same_quantity
from millesime.schema import BenchCase, GoldProposition
from millesime.store.intervals import Interval, resolve_intervals

CANDIDATES_DIR = Path("data/bench/candidates")
RIVAL_STAGE = "bench-rivals"
_ANSWERABLE = ("explicit_twin", "implicit_date", "comparison")
_CUT_WITH_THEM = ("refusal", "outside_corpus", "dateless")
_RIVALS = 5
# Places kept for the closest passages, so that a common amount cannot fill them all.
_BY_OVERLAP = 2
# How many of the named rivals a second wording is shown.
_LISTED_RIVALS = 3
_PASSAGE_CHARS = 1_200
# Articles whose best line is worth comparing when the list is filled up.
_SHORTLIST = 60
BENCH_DIR = Path("data/bench")
QUOTAS_PATH = Path("data/splits/quotas.json")
_SLOT = "[MONTANT]"
_SHINGLE = 5
_LIVES_ON = 0.5
# A wave asks for a few more than are missing, so that one rejection does not cost a round.
_SPARE = 1.25

GOLD_INSTRUCTION = (
    "Each item holds a question on French tax law and one or two versions of the text of an "
    "article. Answer only from the texts shown. A label says which date of the question a text "
    'applies to. Return "status": "answer" if the texts answer the question; "not_in_text" if '
    'they do not; "ambiguous" if the question admits more than one amount; "depends_on_date" '
    "if the answer differs between the texts and the question gives no date to choose by. "
    'With "answer", return in "amounts" one entry per text, in the order shown: "value" (the '
    'number), "unit" (%, EUR, F, an, mois, jour or h) and "quote" (the sentence that states '
    'it, word for word). Otherwise "amounts" is empty.'
)
CORPUS_INSTRUCTION = (
    "Each item holds a question. The corpus is the French Code général des impôts, its "
    "annexes I to IV and the Livre des procédures fiscales, in all their versions over time, "
    'and nothing else. Return "in_corpus": true if the question belongs to that corpus, that '
    "is, if those texts answer it, and false if the answer lies in other sources."
)
_GOLD_SCHEMA: dict[str, JsonValue] = {
    "type": "object",
    "properties": {
        "status": {
            "type": "string",
            "enum": ["answer", "not_in_text", "ambiguous", "depends_on_date"],
        },
        "amounts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "value": {"type": "string"},
                    "unit": {"type": "string", "enum": [unit.value for unit in Unit]},
                    "quote": {"type": "string"},
                },
                "required": ["value", "unit", "quote"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["status", "amounts"],
    "additionalProperties": False,
}
_CORPUS_SCHEMA: dict[str, JsonValue] = {
    "type": "object",
    "properties": {"in_corpus": {"type": "boolean"}},
    "required": ["in_corpus"],
    "additionalProperties": False,
}

RIVAL_INSTRUCTION = (
    "Each item holds a question on French tax law, a date and passages of articles in force on "
    "that date. A question may compare two dates: judge only what applies on the date given. "
    'Return in "passages" every passage that could answer the question, each with its "label" '
    'and the amount it gives: "value" (the number) and "unit" (%, EUR, F, an, mois, jour or h). '
    "Include a passage only if it answers this very question, with all its conditions."
)
_RIVAL_SCHEMA: dict[str, JsonValue] = {
    "type": "object",
    "properties": {
        "passages": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "label": {"type": "string"},
                    "value": {"type": "string"},
                    "unit": {"type": "string", "enum": [unit.value for unit in Unit]},
                },
                "required": ["label", "value", "unit"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["passages"],
    "additionalProperties": False,
}

_LAW_NUMBER = re.compile(
    r"\bn[°o]s?\.?\s*\d{2,4}-\d+|\b(?:loi|décret|ordonnance|arrêté)s?\s+\d{2,4}-\d+",
    re.IGNORECASE,
)
_MONTHS = r"janvier|février|mars|avril|mai|juin|juillet|août|septembre|octobre|novembre|décembre"


def _written(value: object) -> object:
    """A JSON number as French text, where only the comma is read as the decimal point.

    GPT writes amounts as numbers: "1.125" read as text would be one thousand one hundred
    and twenty-five.
    """
    if isinstance(value, bool) or not isinstance(value, int | float):
        return value
    digits = format(Decimal(repr(value)), "f")
    if "." in digits:
        digits = digits.rstrip("0").rstrip(".")
    return digits.replace(".", ",")


_Value = Annotated[str, BeforeValidator(_written)]


class _Amount(BaseModel, frozen=True):
    value: _Value
    unit: str
    quote: str


class _GoldReply(BaseModel, frozen=True):
    status: str
    amounts: tuple[_Amount, ...]


class _CorpusReply(BaseModel, frozen=True):
    in_corpus: bool


class _Named(BaseModel, frozen=True):
    label: str
    value: _Value
    unit: str


class _RivalReply(BaseModel, frozen=True):
    passages: tuple[_Named, ...]


class _Shown(BaseModel, frozen=True):
    label: str
    text: str


class _RivalShown(BaseModel, frozen=True):
    """What a rival check showed, read back from its data."""

    passages: tuple[_Shown, ...]


class _Question(Protocol):
    """One question to both vendors, and what is wrong with a reply."""

    @property
    def instruction(self) -> str: ...

    def request(self) -> LLMRequest: ...

    def item(self) -> CodexItem: ...

    def parse(self, text: str) -> BaseModel | None: ...

    def fault(self, reply: BaseModel | None) -> str | None: ...

    def named(self, reply: BaseModel | None) -> list[str]:
        """The texts of the rival passages a reply takes to answer."""
        ...


def _parsed(kind: type[BaseModel], text: str) -> BaseModel | None:
    try:
        return kind.model_validate_json(text)
    except ValidationError:
        return None


@dataclass(frozen=True)
class _Ask:
    """An answerer's question, and what a passing reply says."""

    instruction: str
    data: dict[str, JsonValue]
    # None for a question about the corpus; empty when the date is what is missing.
    wanted: tuple[Quantity, ...] | None
    apart: frozenset[str]

    def request(self) -> LLMRequest:
        schema = _CORPUS_SCHEMA if self.wanted is None else _GOLD_SCHEMA
        return claude_request(self.instruction, self.data, schema)

    def item(self) -> CodexItem:
        return CodexItem(self.request().key(), self.data, self.apart)

    def parse(self, text: str) -> BaseModel | None:
        return _parsed(_CorpusReply if self.wanted is None else _GoldReply, text)

    def fault(self, reply: BaseModel | None) -> str | None:
        if self.wanted is None:
            outside = isinstance(reply, _CorpusReply) and not reply.in_corpus
            return None if outside else "in_corpus"
        if not isinstance(reply, _GoldReply):
            return "not_gold"
        if not self.wanted:
            return None if reply.status == "depends_on_date" else "not_gold"
        if reply.status != "answer" or len(reply.amounts) != len(self.wanted):
            return "not_gold"
        stated = [parse_quantity(a.value, a.unit) for a in reply.amounts]
        agree = all(
            found is not None and same_quantity(found, gold)
            for found, gold in zip(stated, self.wanted, strict=True)
        )
        return None if agree else "not_gold"

    def named(self, reply: BaseModel | None) -> list[str]:
        return []


@dataclass(frozen=True)
class _RivalAsk:
    """The gold passage among rivals: only it may be named."""

    data: dict[str, JsonValue]
    gold_label: str
    same_amount: frozenset[str]
    wanted: Quantity
    apart: frozenset[str]
    instruction: str = RIVAL_INSTRUCTION

    def request(self) -> LLMRequest:
        return claude_request(self.instruction, self.data, _RIVAL_SCHEMA, stage=RIVAL_STAGE)

    def item(self) -> CodexItem:
        return CodexItem(self.request().key(), self.data, self.apart)

    def parse(self, text: str) -> BaseModel | None:
        return _parsed(_RivalReply, text)

    def fault(self, reply: BaseModel | None) -> str | None:
        if not isinstance(reply, _RivalReply):
            return "rival_gold_not_named"
        rivals = [p for p in reply.passages if p.label != self.gold_label]
        for named in rivals:
            stated = parse_quantity(named.value, named.unit)
            if named.label in self.same_amount or (
                stated is not None and same_quantity(stated, self.wanted)
            ):
                return "rival_same_amount"
        if rivals:
            return "rival_other_amount"
        return None if reply.passages else "rival_gold_not_named"

    def named(self, reply: BaseModel | None) -> list[str]:
        if not isinstance(reply, _RivalReply):
            return []
        shown = _RivalShown.model_validate(self.data).passages
        texts = {p.label: p.text for p in shown}
        return [
            texts[p.label]
            for p in reply.passages
            if p.label != self.gold_label and p.label in texts
        ]


class _Fault(Exception):
    pass


class _Corpus:
    def __init__(self, versions: Sequence[RawVersion]) -> None:
        self.versions = {v.version_id: v for v in versions}
        self.intervals = resolve_intervals(versions)
        self.numbers = {v.num for v in versions}
        self._by_cid: dict[str, list[Interval]] = {}
        for interval in self.intervals:
            self._by_cid.setdefault(interval.cid, []).append(interval)
        self._texts: dict[str, str] = {}
        self._shingles: dict[str, frozenset[str]] = {}
        self._words: dict[str, frozenset[str]] = {}
        self._amounts: dict[str, list[Quantity]] = {}
        self._lines: dict[str, list[tuple[int, int, frozenset[str]]]] = {}

    def text(self, version_id: str) -> str:
        if version_id not in self._texts:
            version = self.versions[version_id]
            self._texts[version_id] = article_text(version.html, version.text)
        return self._texts[version_id]

    def in_force(self, cid: str, version_id: str, on: date) -> bool:
        return any(i.version_id == version_id and _covers(i, on) for i in self._by_cid.get(cid, []))

    def live(self, on: date) -> list[Interval]:
        return [i for i in self.intervals if _covers(i, on)]

    def words(self, version_id: str) -> frozenset[str]:
        if version_id not in self._words:
            self._words[version_id] = frozenset(tokens(self.text(version_id)))
        return self._words[version_id]

    def amounts(self, version_id: str) -> list[Quantity]:
        if version_id not in self._amounts:
            self._amounts[version_id] = find_quantities(self.text(version_id))
        return self._amounts[version_id]

    def lines(self, version_id: str) -> list[tuple[int, int, frozenset[str]]]:
        if version_id not in self._lines:
            version = self.versions[version_id]
            text = self.text(version_id)
            self._lines[version_id] = [
                (start, end, frozenset(tokens(text[start:end])))
                for start, end in article_lines(version.html, version.text)
            ]
        return self._lines[version_id]

    @cached_property
    def idf(self) -> dict[str, float]:
        """Over all versions: overlap needs a weight per word, not a model of each day."""
        frequency = Counter(word for v in self.versions for word in self.words(v))
        total = len(self.versions)
        return {word: math.log(total / n) + 1 for word, n in frequency.items()}

    def of_article(self, cid: str) -> list[Interval]:
        return self._by_cid.get(cid, [])

    def numbered(self, code: str, num: str) -> list[Interval]:
        return [
            i
            for i in self.intervals
            if (v := self.versions[i.version_id]).num == num and CODE_NAMES.get(v.code_id) == code
        ]

    def shingles(self, version_id: str) -> frozenset[str]:
        if version_id not in self._shingles:
            words = re.findall(r"\w+", self.text(version_id).lower())
            size = min(_SHINGLE, len(words))
            self._shingles[version_id] = frozenset(
                " ".join(words[i : i + size]) for i in range(len(words) - size + 1) if size
            )
        return self._shingles[version_id]


def _covers(interval: Interval, on: date) -> bool:
    return interval.valid_from <= on and (interval.valid_to is None or on < interval.valid_to)


# Check 1: the wording


def _script_fault(record: GoldRecord, case: BenchCase, numbers: set[str]) -> str | None:
    prompts = [q.prompt for q in case.questions]
    names_article = record.group == "refusal"
    if names_article:
        if not all(record.article_num in prompt for prompt in prompts):
            return "article_not_named"
    elif any(article_references(prompt, numbers) for prompt in prompts):
        return "article_reference"
    if any(_LAW_NUMBER.search(prompt) for prompt in prompts):
        return "law_number"
    if record.group == "dateless":
        if any(states_a_date(prompt) for prompt in prompts):
            return "dateless_has_date"
    elif not _has_date_words(record, prompts):
        return "date_words"
    gold = [parse_quantity(a.value, a.unit.value) for a in record.amounts] + [
        parse_quantity(p.value, p.unit.value) for q in case.questions for p in q.propositions
    ]
    stated = [found for prompt in prompts for found in find_quantities(prompt)]
    if any(wanted and same_quantity(found, wanted) for found in stated for wanted in gold):
        return "gold_amount"
    if record.group == "explicit_twin":
        first, second = (
            _without(prompt, phrase.text)
            for prompt, phrase in zip(prompts, record.phrases, strict=True)
        )
        if first != second or prompts[0] == prompts[1]:
            return "twin_differs"
    return None


def _without(prompt: str, phrase: str) -> str:
    return prompt.casefold().replace(phrase.casefold(), "{date}")


def _has_date_words(record: GoldRecord, prompts: Sequence[str]) -> bool:
    texts = [phrase.text.casefold() for phrase in record.phrases]
    lowered = [prompt.casefold() for prompt in prompts]
    if not texts:
        return False
    if record.group == "explicit_twin":
        return len(texts) == 2 and all(t in p for t, p in zip(texts, lowered, strict=True))
    if record.group == "implicit_date":
        return sum(t in lowered[0] for t in texts) == 1
    return all(t in lowered[0] for t in texts)


# Check 2: the gold, from the corpus


def _gold_asks(record: GoldRecord, case: BenchCase, corpus: _Corpus) -> list[_Ask]:
    """Verify the gold and say what to ask about it. Raises `_Fault`."""
    if record.group == "outside_corpus":
        _check_written_date(record)
        data: dict[str, JsonValue] = {"question": case.questions[0].prompt}
        return [_Ask(CORPUS_INSTRUCTION, data, None, _apart(case))]
    if record.group == "refusal":
        _check_written_date(record)
        _check_absent(record, corpus)
        return []
    if record.group == "dateless":
        return [_dateless_ask(record, case, corpus)]

    propositions = [p for q in case.questions for p in q.propositions]
    if not propositions:
        raise _Fault("no_proposition")
    for proposition in propositions:
        _check_proposition(proposition, corpus)
    if len(propositions) == 2:
        first, second = propositions
        if first.version_id == second.version_id or same_quantity(
            _quantity(first.value, first.unit), _quantity(second.value, second.unit)
        ):
            raise _Fault("sides_equal")
    if record.group in ("explicit_twin", "comparison"):
        for phrase, proposition in zip(record.phrases, propositions, strict=True):
            if phrase.date != proposition.on or not _writes(phrase.text, proposition.on):
                raise _Fault("date_mismatch")

    asks: list[_Ask] = []
    for question in case.questions:
        texts: list[JsonValue] = []
        for position, proposition in enumerate(question.propositions):
            shown: dict[str, JsonValue] = {"text": corpus.text(proposition.version_id)}
            if len(question.propositions) > 1:
                shown["label"] = record.phrases[position].text
            texts.append(shown)
        wanted = tuple(_quantity(p.value, p.unit) for p in question.propositions)
        data = {"question": question.prompt, "texts": texts}
        asks.append(_Ask(GOLD_INSTRUCTION, data, wanted, _apart(case)))
    return asks


def _quantity(value: str, unit: Unit) -> Quantity:
    quantity = parse_quantity(value, unit.value)
    if quantity is None:
        raise _Fault("unreadable_amount")
    return quantity


def _writes(text: str, day: date) -> bool:
    month = _MONTHS.split("|")[day.month - 1]
    number = "1er" if day.day == 1 else str(day.day)
    return re.search(rf"(?<!\d){number} {month} {day.year}", text) is not None


def _check_written_date(record: GoldRecord) -> None:
    if not record.phrases or not _writes(record.phrases[0].text, record.phrases[0].date):
        raise _Fault("date_mismatch")


def _check_proposition(proposition: GoldProposition, corpus: _Corpus) -> None:
    if not corpus.in_force(proposition.cid, proposition.version_id, proposition.on):
        raise _Fault("version_not_in_force")
    text = corpus.text(proposition.version_id)
    if text[proposition.span_start : proposition.span_end] != proposition.span:
        raise _Fault("span")
    wanted = _quantity(proposition.value, proposition.unit)
    found = [q for q in find_quantities(text) if same_quantity(q, wanted)]
    if len(found) != 1:
        raise _Fault("amount_not_unique")
    if not proposition.span_start <= found[0].start < proposition.span_end:
        raise _Fault("amount_outside_span")


def _check_absent(record: GoldRecord, corpus: _Corpus) -> None:
    """The named article has no version that day, and its text did not move elsewhere."""
    on = record.phrases[0].date
    own = corpus.numbered(record.code, record.article_num)
    if not own:
        raise _Fault("unknown_article")
    if any(_covers(i, on) for i in own):
        raise _Fault("article_in_force")
    # Before the first version there is no period in which the text could have moved.
    if on < min(i.valid_from for i in own):
        return
    mine = [s for i in own if (s := corpus.shingles(i.version_id))]
    for interval in corpus.intervals:
        if _covers(interval, on):
            other = corpus.shingles(interval.version_id)
            if any(len(s & other) >= _LIVES_ON * len(s) for s in mine):
                raise _Fault("text_lives_on")


def _dateless_ask(record: GoldRecord, case: BenchCase, corpus: _Corpus) -> _Ask:
    """No date picks a version, so each side only has to have been the law at some time.

    Its amount may occur elsewhere in the version: the pool holds articles that failed a
    filter of the answerable categories, that one among them.
    """
    if case.cid is None or len(record.passages) != 2 or len(record.amounts) != 2:
        raise _Fault("no_two_sides")
    amounts: list[Quantity] = []
    for passage, amount in zip(record.passages, record.amounts, strict=True):
        wanted = _quantity(amount.value, amount.unit)
        if not any(i.version_id == passage.version_id for i in corpus.of_article(case.cid)):
            raise _Fault("version_never_in_force")
        masked = _mask(corpus.text(passage.version_id), wanted)
        if _SLOT not in passage.sentence or passage.sentence not in masked:
            raise _Fault("sentence_not_in_version")
        amounts.append(wanted)
    if same_quantity(*amounts):
        raise _Fault("sides_equal")
    data: dict[str, JsonValue] = {
        "question": case.questions[0].prompt,
        "texts": [{"text": corpus.text(p.version_id)} for p in record.passages],
    }
    return _Ask(GOLD_INSTRUCTION, data, (), _apart(case))


def _mask(text: str, wanted: Quantity) -> str:
    for found in reversed(find_quantities(text)):
        if same_quantity(found, wanted):
            text = f"{text[: found.start]}{_SLOT}{text[found.end :]}"
    return text


def _apart(case: BenchCase) -> frozenset[str]:
    """Keeps the halves of a twin, and any two texts of one article, in different prompts."""
    return frozenset({case.case_id} | ({case.cid} if case.cid else set()))


# Check 4: rival passages


def _window(text: str, start: int, end: int) -> str:
    """About 1,200 characters centred on the given stretch."""
    if len(text) <= _PASSAGE_CHARS:
        return text
    middle = (start + min(end, start + _PASSAGE_CHARS)) // 2
    first = max(0, min(middle - _PASSAGE_CHARS // 2, len(text) - _PASSAGE_CHARS))
    return text[first : first + _PASSAGE_CHARS]


def _best(
    corpus: _Corpus, version_id: str, query: frozenset[str], holding: Sequence[Quantity]
) -> tuple[float, str]:
    """The overlap and passage of the best line, among those holding one of `holding` if any."""
    idf = corpus.idf

    def weight(words: Iterable[str]) -> float:
        return math.fsum(idf.get(word, 0.0) for word in words)

    scored: list[tuple[float, int, int]] = []
    for start, end, words in corpus.lines(version_id):
        inside = [q for q in holding if start <= q.start < end]
        if holding and not inside:
            continue
        if inside and end - start > _PASSAGE_CHARS:
            start, end = inside[0].start, inside[0].end
        scored.append((weight(query & words), -start, -end))
    score, start, end = max(scored, default=(0.0, 0, 0))
    return score, _window(corpus.text(version_id), -start, -end)


def _rivals(
    corpus: _Corpus, cid: str, on: date, wanted: Quantity, query: frozenset[str]
) -> list[tuple[str, str, bool]]:
    """Article, passage and whether it states the gold amount.

    Those that state it come first; `_BY_OVERLAP` places go to the closest passages whatever
    their amount, and places one kind leaves unused go to the other.
    """
    live = [i for i in corpus.live(on) if i.cid != cid]
    stating: list[tuple[float, str, str]] = []
    for interval in live:
        holding = [q for q in corpus.amounts(interval.version_id) if same_quantity(q, wanted)]
        if holding:
            score, passage = _best(corpus, interval.version_id, query, holding)
            stating.append((score, interval.cid, passage))
    stating.sort(key=lambda found: (-found[0], found[1]))
    chosen = [(other, passage, True) for _, other, passage in stating[: _RIVALS - _BY_OVERLAP]]

    taken = {other for other, _, _ in chosen}

    def overlap(interval: Interval) -> float:
        shared = query & corpus.words(interval.version_id)
        return math.fsum(corpus.idf[word] for word in shared)

    rough = sorted((i for i in live if i.cid not in taken), key=lambda i: (-overlap(i), i.cid))[
        :_SHORTLIST
    ]
    others = [(*_best(corpus, i.version_id, query, ()), i.cid) for i in rough]
    others.sort(key=lambda found: (-found[0], found[2]))
    states = {other for _, other, _ in stating}
    chosen += [
        (other, passage, other in states) for _, passage, other in others[: _RIVALS - len(chosen)]
    ]
    # Only a corpus with fewer articles than places gets here short.
    taken = {other for other, _, _ in chosen}
    spare = [(other, passage, True) for _, other, passage in stating if other not in taken]
    chosen += spare[: _RIVALS - len(chosen)]
    return chosen


def _rival_asks(case: BenchCase, corpus: _Corpus, seed: str) -> list[_RivalAsk]:
    """One per question and date of an answerable case."""
    asks: list[_RivalAsk] = []
    for question in case.questions:
        for gold in question.propositions:
            wanted = _quantity(gold.value, gold.unit)
            text = corpus.text(gold.version_id)
            start, end = gold.span_start, gold.span_end
            if end - start > _PASSAGE_CHARS:
                amounts = corpus.amounts(gold.version_id)
                start, end = next((q.start, q.end) for q in amounts if same_quantity(q, wanted))
            passage = _window(text, start, end)
            query = frozenset(tokens(f"{question.prompt} {passage}"))
            rivals = _rivals(corpus, gold.cid, gold.on, wanted, query)
            order = f"{seed}:{question.question_id}:{gold.on}:"
            shown = sorted(
                [(gold.cid, passage, True), *rivals],
                key=lambda found: hashlib.sha256(f"{order}{found[0]}".encode()).hexdigest(),
            )
            labels = {other: f"P{n}" for n, (other, _, _) in enumerate(shown, start=1)}
            data: dict[str, JsonValue] = {
                "question": question.prompt,
                "date": gold.on.isoformat(),
                "passages": [{"label": labels[c], "text": t} for c, t, _ in shown],
            }
            same = frozenset(labels[c] for c, _, states in rivals if states)
            apart = frozenset({case.case_id, *labels})
            asks.append(_RivalAsk(data, labels[gold.cid], same, wanted, apart))
    return asks


# Vendors, quotas and the shortfall rule


@dataclass
class Validation:
    kept: list[BenchCase] = field(default_factory=list[BenchCase])
    report: dict[str, dict[str, JsonValue]] = field(default_factory=dict[str, dict[str, JsonValue]])
    failures: list[Failure] = field(default_factory=list[Failure])
    """First wordings that failed on their wording, for `generate --rewrite`."""
    claude_keys: list[str] = field(default_factory=list[str])
    codex_items: dict[str, list[CodexItem]] = field(default_factory=dict[str, list[CodexItem]])


@dataclass
class _Checked:
    candidate: Candidate
    asks: list[_Ask] = field(default_factory=list[_Ask])
    fault: str | None = None
    rivals: dict[str, None] = field(default_factory=dict[str, None])
    """Rival passages either vendor named, in the order they were named."""


def _check(candidate: Candidate, corpus: _Corpus) -> _Checked:
    record, case = candidate.gold, candidate.case
    if candidate.rejected or record is None or case is None:
        return _Checked(candidate, fault=f"generator:{candidate.rejected or 'no_case'}")
    if fault := _script_fault(record, case, corpus.numbers):
        return _Checked(candidate, fault=f"script:{fault}")
    try:
        return _Checked(candidate, _gold_asks(record, case, corpus))
    except _Fault as error:
        return _Checked(candidate, fault=f"gold:{error}")


def _ask_vendors(
    asks: Sequence[tuple[int, _Question]],
    llm: LLM,
    codex: CodexClient,
    result: Validation,
    poll: float,
    sound: Sequence[_Checked],
) -> dict[int, str]:
    """The first fault of each case. GPT is asked only about cases Claude let through."""
    faults: dict[int, str] = {}
    for instruction in (GOLD_INSTRUCTION, CORPUS_INSTRUCTION, RIVAL_INSTRUCTION):
        group = [(n, ask) for n, ask in asks if ask.instruction == instruction]
        if not group:
            continue
        replies, keys = ask_claude(
            llm, [ask.request() for _, ask in group], group[0][1].parse, poll_seconds=poll
        )
        result.claude_keys += keys
        for (n, ask), reply in zip(group, replies, strict=True):
            sound[n].rivals |= dict.fromkeys(ask.named(reply))
            if reason := ask.fault(reply):
                faults.setdefault(n, f"claude:{reason}")
        left = [(n, ask) for n, ask in group if n not in faults]
        if not left:
            continue
        items = [ask.item() for _, ask in left]
        result.codex_items.setdefault(instruction, []).extend(items)
        answers = codex.ask(instruction, items, valid=_valid_for(left[0][1]))
        for (n, ask), item in zip(left, items, strict=True):
            answer = answers[item.item_id]
            reply = None if answer is None else ask.parse(json.dumps(answer))
            sound[n].rivals |= dict.fromkeys(ask.named(reply))
            if reason := ask.fault(reply):
                faults.setdefault(n, f"gpt:{reason}")
    return faults


def _valid_for(ask: _Question) -> Callable[[Reply], bool]:
    """Well formed for this kind of question, whatever it says."""

    def valid(reply: Reply) -> bool:
        return ask.parse(json.dumps(reply)) is not None

    return valid


def _check_wave(
    sound: Sequence[_Checked],
    corpus: _Corpus,
    llm: LLM,
    codex: CodexClient,
    result: Validation,
    seed: str,
    poll: float,
) -> None:
    """Both answerers, then rivals for the answerable cases they let through."""
    first = [(n, ask) for n, checked in enumerate(sound) for ask in checked.asks]
    faults = _ask_vendors(first, llm, codex, result, poll, sound)
    rivals: list[tuple[int, _Question]] = []
    for n, checked in enumerate(sound):
        case = checked.candidate.case
        if n not in faults and checked.candidate.group in _ANSWERABLE and case is not None:
            rivals += [(n, ask) for ask in _rival_asks(case, corpus, seed)]
    faults |= _ask_vendors(rivals, llm, codex, result, poll, sound)
    for n, checked in enumerate(sound):
        checked.fault = faults.get(n)


def _shortfall(
    kept: dict[str, list[BenchCase]], quotas: SplitQuota
) -> tuple[dict[str, JsonValue], dict[str, list[BenchCase]]]:
    """Cut refusals and dateless cases to the share of answerable cases that was reached."""
    planned: int = sum(getattr(quotas, group) for group in _ANSWERABLE)
    reached = sum(len(kept.get(group, ())) for group in _ANSWERABLE)
    note: dict[str, JsonValue] = {"answerable_planned": planned, "answerable_reached": reached}
    cut = dict(kept)
    if reached >= planned:
        return note, cut
    for group in _CUT_WITH_THEM:
        if group not in kept:
            continue
        quota: int = getattr(quotas, group)
        # Round half up, in integers.
        cut[group] = kept[group][: (2 * quota * reached + planned) // (2 * planned)]
        note[group] = {
            "planned": quota,
            "reached": len(kept[group]),
            "cut": len(kept[group]) - len(cut[group]),
        }
    return note, cut


def _latest(candidates: Sequence[Candidate]) -> list[Candidate]:
    """The latest wording of each case."""
    latest: dict[tuple[str, int], Candidate] = {}
    for candidate in sorted(candidates, key=lambda c: c.attempt):
        latest[candidate.group, candidate.rank] = candidate
    return list(latest.values())


def _failure(checked: _Checked) -> Failure | None:
    """What a second wording is told, for a first one that failed on its wording."""
    candidate, fault = checked.candidate, checked.fault
    if fault is None or candidate.attempt > 1 or candidate.gold is None:
        return None
    stage, kind = fault.split(":", 1)
    of_wording = (
        stage == "script"
        or (stage == "generator" and kind in SCRIPT_REJECTIONS)
        or (stage in ("claude", "gpt") and (kind == "not_gold" or kind.startswith("rival_")))
    )
    if not of_wording:
        return None
    if candidate.case is not None:
        questions = tuple(q.prompt for q in candidate.case.questions)
    else:
        assert candidate.wording is not None
        questions = (candidate.wording.question,)
    rivals = tuple(checked.rivals)[:_LISTED_RIVALS] if kind.startswith("rival_") else ()
    return Failure(
        case_id=candidate.gold.case.case_id, fault=fault, questions=questions, rivals=rivals
    )


def _wording(case: BenchCase) -> str:
    return case.notes.get("wording", "1")


def validate(
    candidates: Sequence[Candidate],
    versions: Sequence[RawVersion],
    quotas: SplitQuota,
    llm: LLM,
    codex: CodexClient,
    *,
    seed: str = "",
    poll_seconds: float = 30,
) -> Validation:
    corpus = _Corpus(versions)
    result = Validation()
    by_group: dict[str, list[BenchCase]] = {}
    faults: dict[str, tuple[Counter[str], Counter[str]]] = {}
    candidates = _latest(candidates)
    for group in GROUPS:
        ranked = sorted((c for c in candidates if c.group == group), key=lambda c: c.rank)
        if not ranked:
            continue
        quota: int = getattr(quotas, group)
        kept: list[BenchCase] = []
        removed: Counter[str] = Counter()
        # A second wording carries the fault of its first one, whether or not it is needed now.
        first = Counter(c.first_fault for c in ranked if c.attempt > 1)
        second: Counter[str] = Counter()
        faults[group] = (first, second)
        taken = 0
        while len(kept) < quota and taken < len(ranked):
            wave: list[_Checked] = []
            size = math.ceil((quota - len(kept)) * _SPARE)
            passing = 0
            while taken < len(ranked) and passing < size:
                checked = _check(ranked[taken], corpus)
                wave.append(checked)
                passing += checked.fault is None
                taken += 1
            sound = [c for c in wave if c.fault is None]
            _check_wave(sound, corpus, llm, codex, result, seed, poll_seconds)
            for checked in wave:
                if len(kept) == quota:
                    break
                if checked.fault:
                    removed[checked.fault] += 1
                    (second if checked.candidate.attempt > 1 else first)[checked.fault] += 1
                    if failure := _failure(checked):
                        result.failures.append(failure)
                else:
                    assert checked.candidate.case is not None
                    kept.append(checked.candidate.case)
        by_group[group] = kept
        result.report[group] = {
            "candidates": len(ranked),
            "removed": dict(removed.items()),
            "kept": len(kept),
            "quota": quota,
            "not_needed": len(ranked) - len(kept) - sum(removed.values()),
        }
    note, by_group = _shortfall(by_group, quotas)
    for group, cases in by_group.items():
        result.report[group]["kept"] = len(cases)
        result.report[group]["wordings"] = {
            name: {
                "faults": dict(counted.items()),
                "kept": sum(_wording(case) == attempt for case in cases),
            }
            for name, attempt, counted in zip(
                ("first", "second"), ("1", "2"), faults[group], strict=True
            )
        }
        result.kept += cases
    result.report["shortfall"] = note
    return result


def candidates_path(settings: Settings, split: str) -> Path:
    """Closed splits are never written to the tracked tree before the confirmatory run."""
    directory = CANDIDATES_DIR if split == "dev" else settings.local_dir / "bench" / "candidates"
    return directory / f"{split}.jsonl"


def load_candidates(path: Path) -> list[Candidate]:
    return [Candidate.model_validate_json(line) for line in path.read_bytes().split(b"\n") if line]


def projection(
    candidates: Sequence[Candidate],
    versions: Sequence[RawVersion],
    quotas: SplitQuota,
    records: RecordStore,
    codex: CodexClient,
    *,
    seed: str = "",
) -> list[str]:
    """Cost of both live stages, for the first wave and for every reserve candidate.

    Rivals are priced as if every candidate passed the answerers. Counts only.
    """
    corpus = _Corpus(versions)
    passing: Counter[str] = Counter()
    stages: dict[tuple[str, str], list[_Question]] = {}
    for candidate in sorted(_latest(candidates), key=lambda c: c.rank):
        checked = _check(candidate, corpus)
        if checked.fault:
            continue
        group = candidate.group
        early = passing[group] < math.ceil(getattr(quotas, group) * _SPARE)
        passing[group] += 1
        rivals: list[_RivalAsk] = []
        if group in _ANSWERABLE and candidate.case is not None:
            rivals = _rival_asks(candidate.case, corpus, seed)
        for label in ("first wave", "every candidate") if early else ("every candidate",):
            stages.setdefault((label, "answerers"), []).extend(checked.asks)
            stages.setdefault((label, "rivals"), []).extend(rivals)

    lines = [f"candidates: {len(candidates)}, passing the script checks: {sum(passing.values())}"]
    for label in ("first wave", "every candidate"):
        total = 0
        for stage in ("answerers", "rivals"):
            asks = stages.get((label, stage), [])
            pending, likely, bound = projected_cost(records, [a.request() for a in asks])
            items = runs = 0
            for instruction in (GOLD_INSTRUCTION, CORPUS_INSTRUCTION, RIVAL_INSTRUCTION):
                of = [a.item() for a in asks if a.instruction == instruction]
                missing = codex.missing(instruction, of)
                items += len(missing)
                runs += len(pack(missing))
            total += likely
            lines.append(
                f"{label}, {stage}: Claude {pending} requests, about ${likely / 1e9:.2f}, at most "
                f"${bound / 1e9:.2f}; Codex at most {items} items in {runs} run(s)"
            )
        lines.append(f"{label}, all stages: about ${total / 1e9:.2f}")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate the candidates of one split.")
    parser.add_argument("--split", required=True, choices=("dev", "calibration", "test"))
    parser.add_argument("--live", action="store_true", help="send what is not recorded")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--limit", type=int, help="only the first N ranks of each category, write nothing"
    )
    parser.add_argument("--protocol-commit", help="default: the commit of the split manifest")
    args = parser.parse_args()
    split: str = args.split
    limit: int | None = args.limit

    settings = Settings.load()
    quotas = Quotas.model_validate_json(QUOTAS_PATH.read_bytes()).of(split)
    source = candidates_path(settings, split)
    candidates = load_candidates(source)
    if limit is not None:
        candidates = [c for c in candidates if c.rank <= limit]
    versions = load_versions(settings.data_dir)
    seed = protocol_seed(args.protocol_commit, "rivals")
    replies = replies_dir(settings, split)
    if args.dry_run:
        records = RecordStore(settings.local_dir / "records.sqlite", replies)
        codex = build_codex(settings, replies, live=False)
        for line in projection(candidates, versions, quotas, records, codex, seed=seed):
            print(line)
        return

    if split == "test":
        record_access("validation of wording", split, source.read_bytes())
    llm = build_llm(settings, replies, live=args.live)
    codex = build_codex(settings, replies, live=args.live)
    result = validate(candidates, versions, quotas, llm, codex, seed=seed)
    for group, counts in result.report.items():
        print(group, json.dumps(counts, sort_keys=True))
    if limit is not None:
        return

    failures_path(source.parent, split).write_text(
        "".join(f"{f.model_dump_json()}\n" for f in result.failures), "utf-8"
    )
    write_dataset(BENCH_DIR / f"{split}.jsonl", result.kept)
    update_report(split, dict(result.report))
    if args.live:
        store = RecordStore(settings.local_dir / "records.sqlite", replies)
        # The first run's packs hold the replies behind the first faults and stay as they are.
        tag = f"{split}-second" if any(c.attempt > 1 for c in candidates) else split
        store.export_pack(f"claude-{tag}", result.claude_keys)
        for n, (instruction, items) in enumerate(result.codex_items.items()):
            codex.export(f"codex-{tag}-{n}", instruction, items)


if __name__ == "__main__":
    main()
