"""Treat the generated candidates as suspect and keep those that survive three checks.

Script checks on the wording, then the gold recomputed from the corpus without the code that
built it, then two vendors who read only the question and the gold text. Candidates are taken
in rank order until the quota of their category is filled; the first failed check is the
recorded reason. Nothing here uses our retriever, agent or verifier.
"""

import argparse
import json
import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from pydantic import BaseModel, JsonValue, ValidationError

from millesime.article_text import article_text
from millesime.bench.codex_cli import ITEMS_PER_RUN, CodexClient, CodexItem, Reply
from millesime.bench.generate import GROUPS, Candidate, GoldRecord
from millesime.bench.masking import (
    REPLIES_DIR,
    article_references,
    ask_claude,
    build_codex,
    build_llm,
    claude_request,
    projected_cost,
    update_report,
    write_dataset,
)
from millesime.bench.splits import Quotas, SplitQuota
from millesime.config import Settings
from millesime.data.corpus import CODE_NAMES, RawVersion, load_versions
from millesime.evals.runs import log_access
from millesime.llm import LLM, LLMRequest, RecordStore
from millesime.quantities import Quantity, Unit, find_quantities, parse_quantity, same_quantity
from millesime.schema import BenchCase, GoldProposition
from millesime.store.intervals import Interval, resolve_intervals

CANDIDATES_DIR = Path("data/bench/candidates")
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

_LAW_NUMBER = re.compile(
    r"\bn[°o]s?\.?\s*\d{2,4}-\d+|\b(?:loi|décret|ordonnance|arrêté)s?\s+\d{2,4}-\d+",
    re.IGNORECASE,
)
_MONTHS = r"janvier|février|mars|avril|mai|juin|juillet|août|septembre|octobre|novembre|décembre"
_ANY_DATE = re.compile(
    rf"\b(?:1er|\d{{1,2}})\s+(?:{_MONTHS})\b|\b(?:{_MONTHS})\s+(?:19|20)\d\d\b"
    r"|\b\d{1,2}/\d{1,2}/\d{2,4}\b|\b\d{4}-\d\d-\d\d\b"
    r"|\b(?:19|20)\d\d\b(?!\s*(?:F\b|francs|€|euros))",
    re.IGNORECASE,
)


class _Amount(BaseModel, frozen=True):
    value: str
    unit: str
    quote: str


class _GoldReply(BaseModel, frozen=True):
    status: str
    amounts: tuple[_Amount, ...]


class _CorpusReply(BaseModel, frozen=True):
    in_corpus: bool


@dataclass(frozen=True)
class _Ask:
    """One question to both vendors, and what a passing reply says."""

    instruction: str
    data: dict[str, JsonValue]
    # None for a question about the corpus; empty when the date is what is missing.
    wanted: tuple[Quantity, ...] | None

    def request(self) -> LLMRequest:
        schema = _CORPUS_SCHEMA if self.wanted is None else _GOLD_SCHEMA
        return claude_request(self.instruction, self.data, schema)

    def item(self) -> CodexItem:
        return CodexItem(self.request().key(), self.data)

    def parse(self, text: str) -> _GoldReply | _CorpusReply | None:
        kind = _CorpusReply if self.wanted is None else _GoldReply
        try:
            return kind.model_validate_json(text)
        except ValidationError:
            return None

    def accepts(self, reply: _GoldReply | _CorpusReply | None) -> bool:
        if isinstance(reply, _CorpusReply):
            return not reply.in_corpus
        if reply is None or self.wanted is None:
            return False
        if not self.wanted:
            return reply.status == "depends_on_date"
        if reply.status != "answer" or len(reply.amounts) != len(self.wanted):
            return False
        stated = [parse_quantity(a.value, a.unit) for a in reply.amounts]
        return all(
            found is not None and same_quantity(found, gold)
            for found, gold in zip(stated, self.wanted, strict=True)
        )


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

    def text(self, version_id: str) -> str:
        if version_id not in self._texts:
            version = self.versions[version_id]
            self._texts[version_id] = article_text(version.html, version.text)
        return self._texts[version_id]

    def in_force(self, cid: str, version_id: str, on: date) -> bool:
        return any(i.version_id == version_id and _covers(i, on) for i in self._by_cid.get(cid, []))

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
        if any(_ANY_DATE.search(prompt) for prompt in prompts):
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
        return [_Ask(CORPUS_INSTRUCTION, data, None)]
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
        asks.append(_Ask(GOLD_INSTRUCTION, data, wanted))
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
    return _Ask(GOLD_INSTRUCTION, data, ())


def _mask(text: str, wanted: Quantity) -> str:
    for found in reversed(find_quantities(text)):
        if same_quantity(found, wanted):
            text = f"{text[: found.start]}{_SLOT}{text[found.end :]}"
    return text


# Check 3 and the quotas


@dataclass
class Validation:
    kept: list[BenchCase] = field(default_factory=list[BenchCase])
    report: dict[str, dict[str, JsonValue]] = field(default_factory=dict[str, dict[str, JsonValue]])
    claude_keys: list[str] = field(default_factory=list[str])
    codex_items: dict[str, list[CodexItem]] = field(default_factory=dict[str, list[CodexItem]])


@dataclass
class _Checked:
    candidate: Candidate
    asks: list[_Ask] = field(default_factory=list[_Ask])
    fault: str | None = None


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
    wave: Sequence[_Checked], llm: LLM, codex: CodexClient, result: Validation, poll: float
) -> dict[int, str]:
    """Faults by position in the wave. GPT is asked only about what Claude let through."""
    faults: dict[int, str] = {}
    asks = [(n, ask) for n, checked in enumerate(wave) for ask in checked.asks]
    for instruction in (GOLD_INSTRUCTION, CORPUS_INSTRUCTION):
        group = [(n, ask) for n, ask in asks if ask.instruction == instruction]
        if not group:
            continue
        reason = "in_corpus" if instruction == CORPUS_INSTRUCTION else "not_gold"
        replies, keys = ask_claude(
            llm,
            [ask.request() for _, ask in group],
            group[0][1].parse,
            poll_seconds=poll,
        )
        result.claude_keys += keys
        for (n, ask), reply in zip(group, replies, strict=True):
            if not ask.accepts(reply):
                faults[n] = f"claude:{reason}"
        left = [(n, ask) for n, ask in group if n not in faults]
        if not left:
            continue
        items = [ask.item() for _, ask in left]
        result.codex_items.setdefault(instruction, []).extend(items)
        answers = codex.ask(instruction, items, valid=_valid_for(left[0][1]))
        for (n, ask), item in zip(left, items, strict=True):
            answer = answers[item.item_id]
            if answer is None or not ask.accepts(ask.parse(json.dumps(answer))):
                faults[n] = f"gpt:{reason}"
    return faults


def _valid_for(ask: _Ask) -> Callable[[Reply], bool]:
    """Well formed for this kind of question, whatever it says."""

    def valid(reply: Reply) -> bool:
        return ask.parse(json.dumps(reply)) is not None

    return valid


def validate(
    candidates: Sequence[Candidate],
    versions: Sequence[RawVersion],
    quotas: SplitQuota,
    llm: LLM,
    codex: CodexClient,
    *,
    poll_seconds: float = 30,
) -> Validation:
    corpus = _Corpus(versions)
    result = Validation()
    for group in GROUPS:
        ranked = sorted((c for c in candidates if c.group == group), key=lambda c: c.rank)
        if not ranked:
            continue
        quota: int = getattr(quotas, group)
        kept: list[BenchCase] = []
        removed: Counter[str] = Counter()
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
            faults = _ask_vendors(sound, llm, codex, result, poll_seconds)
            for n, checked in enumerate(sound):
                checked.fault = faults.get(n)
            for checked in wave:
                if len(kept) == quota:
                    break
                if checked.fault:
                    removed[checked.fault] += 1
                else:
                    assert checked.candidate.case is not None
                    kept.append(checked.candidate.case)
        result.kept += kept
        result.report[group] = {
            "candidates": len(ranked),
            "removed": dict(removed),
            "kept": len(kept),
            "quota": quota,
            "not_needed": len(ranked) - len(kept) - sum(removed.values()),
        }
    return result


def load_candidates(path: Path) -> list[Candidate]:
    return [Candidate.model_validate_json(line) for line in path.read_bytes().split(b"\n") if line]


def _dry_run(
    candidates: Sequence[Candidate], corpus: _Corpus, quotas: SplitQuota, settings: Settings
) -> None:
    """The first wave of each category, and what every candidate would cost at most."""
    first: list[_Ask] = []
    every: list[_Ask] = []
    passing: Counter[str] = Counter()
    for candidate in sorted(candidates, key=lambda c: c.rank):
        checked = _check(candidate, corpus)
        if checked.fault:
            continue
        every += checked.asks
        if passing[candidate.group] < math.ceil(getattr(quotas, candidate.group) * _SPARE):
            first += checked.asks
        passing[candidate.group] += 1

    records = RecordStore(settings.local_dir / "records.sqlite", REPLIES_DIR)
    codex = build_codex(settings, live=False)
    print(f"candidates: {len(candidates)}, passing the script checks: {sum(passing.values())}")
    for label, asks in (("first wave", first), ("every candidate", every)):
        pending, likely, bound = projected_cost(records, [a.request() for a in asks])
        missing = sum(
            len(
                codex.missing(instruction, [a.item() for a in asks if a.instruction == instruction])
            )
            for instruction in (GOLD_INSTRUCTION, CORPUS_INSTRUCTION)
        )
        print(
            f"{label}: Claude {pending} requests, about ${likely / 1e9:.2f}, at most "
            f"${bound / 1e9:.2f}; Codex at most {missing} items, "
            f"{math.ceil(missing / ITEMS_PER_RUN)} run(s)"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate the candidates of one split.")
    parser.add_argument("--split", required=True, choices=("dev", "calibration", "test"))
    parser.add_argument("--live", action="store_true", help="send what is not recorded")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--limit", type=int, help="only the first N ranks of each category, write nothing"
    )
    args = parser.parse_args()
    split: str = args.split
    limit: int | None = args.limit

    settings = Settings.load()
    quotas = Quotas.model_validate_json(QUOTAS_PATH.read_bytes()).of(split)
    candidates = load_candidates(CANDIDATES_DIR / f"{split}.jsonl")
    if limit is not None:
        candidates = [c for c in candidates if c.rank <= limit]
    versions = load_versions(settings.data_dir)
    if args.dry_run:
        _dry_run(candidates, _Corpus(versions), quotas, settings)
        return

    llm = build_llm(settings, live=args.live)
    codex = build_codex(settings, live=args.live)
    result = validate(candidates, versions, quotas, llm, codex)
    for group, counts in result.report.items():
        print(group, json.dumps(counts, sort_keys=True))
    if limit is not None:
        return

    path = BENCH_DIR / f"{split}.jsonl"
    write_dataset(path, result.kept)
    if split == "test":
        log_access("built by the validation of the wording", split)
    update_report(split, dict(result.report))
    if args.live:
        store = RecordStore(settings.local_dir / "records.sqlite", REPLIES_DIR)
        store.export_pack(f"claude-{split}", result.claude_keys)
        for n, (instruction, items) in enumerate(result.codex_items.items()):
            codex.export(f"codex-{split}-{n}", instruction, items)


if __name__ == "__main__":
    main()
