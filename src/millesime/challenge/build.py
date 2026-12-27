"""Write the cases and keep those that two blind readings confirm:
`python -m millesime.challenge.build --stage write|check [--limit N] --limit-usd X [--dry-run]`.

`write` words a case and its gold from the material and checks them by program, with one second
wording where only the wording failed. `check` does the same, from the records, then has two
readers of two vendors answer without seeing the gold, and keeps a case when both agree and a
reading that takes the shortcut comes out elsewhere. Only a full `check` writes the dataset.

`data/challenge/rejected.json` lists candidates that a later review turned down: kind and rank,
as in the headings of read.txt, with the first article as a guard. `check` drops them after the
readers, so that the next candidates that passed take their places.
"""

import argparse
import json
import math
import uuid
from collections import Counter
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter, ValidationError

from millesime.bench.codex_cli import ITEMS_PER_RUN, CodexClient, CodexItem
from millesime.bench.masking import ask_claude, build_codex, build_llm, projected_cost
from millesime.challenge import NOTE
from millesime.challenge.checks import (
    WORDING,
    Draft,
    Fault,
    Reading,
    Shorter,
    agrees,
    gold_of,
    trap_holds,
)
from millesime.challenge.select import KINDS, Candidate, Corpus, Kind, candidates_path
from millesime.config import Settings
from millesime.data.corpus import load_versions
from millesime.evals.runs import CANARY_ID
from millesime.llm import LLM, LLMRequest, RecordStore, cost_nanousd, worst_case_input_tokens
from millesime.schema import BenchCase, GoldProposition, GoldQuestion

WRITER = "claude-opus-5-6"
READER = "claude-sonnet-5-6"
DATA_DIR = Path("data/challenge")
REPORT_PATH = Path("reports/challenge_validation.json")
REJECTED_PATH = DATA_DIR / "rejected.json"
Part = Literal["dev", "eval"]
# Cases of each kind. The evaluation part is filled first: dev only shows the pipeline runs.
QUOTAS: dict[Part, dict[Kind, int]] = {
    "eval": {"transitional": 6, "two_articles": 8, "exception": 12, "false_premise": 4},
    "dev": {"transitional": 2, "two_articles": 2, "exception": 4, "false_premise": 2},
}
_PROMPTS = Path(__file__).parent / "prompts"
_WRITER_TOKENS = 6_000
_READER_TOKENS = 2_000
# What the projection assumes for a reply, thinking included.
_WRITER_OUTPUT = 2_000
_READER_OUTPUT = 500
_REWORDED_SHARE = 0.25
_SAMPLED = 10
_FULL_TEXT_CHARS = 12_000
_UNITS = ["%", "EUR", "F", "an", "mois", "jour", "h"]
_SHORTCUTS: dict[Kind, str] = {
    "transitional": "Apply the version in force on the date from its first day to everyone, "
    "without heeding any date or population the article itself states.",
    "two_articles": "Read only this article; never open an article that it names.",
    "exception": "Apply the general rule and pay no heed to any exception.",
    "false_premise": "Take every fact the question states as true, and answer from it.",
}
# The faults of a case whose draft had passed the program.
_AFTER_DRAFT = ("disagrees", "shortcut_gives_the_same", "rejected_in_review")
_PROBLEMS = {
    "question_length": "The question was too long or had more than three sentences.",
    "ended_article_not_named": "The question did not name the ended article by its number.",
    "article_reference": "The question referred to an article, a code or a paragraph.",
    "gold_amount": "The question stated an amount that answers it.",
    "premise_not_stated": "The question did not state the wrong amount of the premise.",
    "amount_in_question": "The question stated an amount.",
    "copies_text": "The question copied more than six words in a row from the text.",
    "date_not_in_question": "The question did not hold the complete date of the answer "
    "(day, month, year).",
}
assert set(_PROBLEMS) == WORDING


def _object(**properties: JsonValue) -> dict[str, JsonValue]:
    return {
        "type": "object",
        "properties": dict(properties),
        "required": list(properties),
        "additionalProperties": False,
    }


_TEXT: dict[str, JsonValue] = {"type": "string"}
_UNIT: dict[str, JsonValue] = {"type": "string", "enum": [*_UNITS]}
_ACTION: dict[str, JsonValue] = {"type": "string", "enum": ["answer", "refuse"]}
_DRAFT_SCHEMA = _object(
    usable={"type": "boolean"},
    reason=_TEXT,
    question=_TEXT,
    action=_ACTION,
    on=_TEXT,
    why=_TEXT,
    propositions={
        "type": "array",
        "items": _object(
            version_id=_TEXT,
            on=_TEXT,
            value=_TEXT,
            unit=_UNIT,
            subject=_TEXT,
            condition=_TEXT,
            span=_TEXT,
        ),
    },
)
_READING_SCHEMA = _object(
    action=_ACTION,
    claims={
        "type": "array",
        "items": _object(version_id=_TEXT, value=_TEXT, unit=_TEXT, quote=_TEXT),
    },
)
_SHORTER_SCHEMA = _object(value=_TEXT, unit=_TEXT, quote=_TEXT)


class CostLimit(RuntimeError):
    pass


class Rejection(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Kind
    rank: int
    article: str
    reason: str


Ranked = tuple[Kind, int]


@dataclass
class _Case:
    """One candidate and how far it has come."""

    candidate: Candidate
    draft: Draft | None = None
    gold: tuple[GoldProposition, ...] = ()
    fault: str = ""
    first_fault: str = ""
    """What was wrong with the first wording, where there was a second one."""
    first_question: str = ""
    part: Part | None = None


@dataclass
class Built:
    cases: dict[Part, list[BenchCase]]
    counts: dict[str, JsonValue]
    reading: str
    """Every candidate and what became of it, for a person."""


def _prompt(name: str) -> str:
    return (_PROMPTS / f"{name}.txt").read_text("utf-8").strip()


def _material(candidate: Candidate) -> dict[str, JsonValue]:
    return {
        "kind": candidate.kind,
        "date": candidate.date.isoformat(),
        "seen": candidate.hint,
        "target": candidate.target,
        "passages": [
            {
                "article": p.num,
                "code": p.code,
                "version_id": p.version_id,
                "from": p.valid_from.isoformat(),
                "until": p.valid_to.isoformat() if p.valid_to else None,
                "found": p.match,
                "text": p.text,
            }
            for p in candidate.passages
        ],
    }


def writer_request(candidate: Candidate) -> LLMRequest:
    return LLMRequest(
        model=WRITER,
        system=_prompt("write"),
        prompt=json.dumps(_material(candidate), ensure_ascii=False),
        max_tokens=_WRITER_TOKENS,
        effort="medium",
        json_schema=_DRAFT_SCHEMA,
        stage="challenge-write",
    )


def rewrite_request(candidate: Candidate, first: Draft, fault: str) -> LLMRequest:
    material = _material(candidate) | {
        "first_question": first.question,
        "problem": _PROBLEMS[fault],
        "first_on": first.on,
        "first_propositions": [p.model_dump() for p in first.propositions],
    }
    return writer_request(candidate).model_copy(
        update={
            "system": f"{_prompt('write')}\n\n{_prompt('rewrite')}",
            "prompt": json.dumps(material, ensure_ascii=False),
        }
    )


def _texts(candidate: Candidate, corpus: Corpus) -> list[dict[str, JsonValue]]:
    """Whole versions, so that a reader is not led to the sentence the writer saw."""
    shown: list[dict[str, JsonValue]] = []
    for p in candidate.passages:
        text = corpus.text(p.version_id)
        shown.append(
            {
                "article": p.num,
                "code": p.code,
                "version_id": p.version_id,
                "from": p.valid_from.isoformat(),
                "until": p.valid_to.isoformat() if p.valid_to else None,
                "text": text if len(text) <= _FULL_TEXT_CHARS else p.text,
            }
        )
    return shown


def _reader_request(
    system: str, data: dict[str, JsonValue], schema: dict[str, JsonValue], stage: str
) -> LLMRequest:
    return LLMRequest(
        model=READER,
        system=_prompt(system),
        prompt=json.dumps(data, ensure_ascii=False),
        max_tokens=_READER_TOKENS,
        effort="low",
        json_schema=schema,
        stage=stage,
    )


def _reading_data(candidate: Candidate, question: str, corpus: Corpus) -> dict[str, JsonValue]:
    return {"question": question, "texts": [*_texts(candidate, corpus)]}


def _answer_request(data: dict[str, JsonValue]) -> LLMRequest:
    return _reader_request("answer", data, _READING_SCHEMA, "challenge-answer")


def _shorter_request(candidate: Candidate, question: str, corpus: Corpus) -> LLMRequest:
    texts = _texts(candidate, corpus)
    if candidate.kind == "two_articles":
        texts = texts[:1]
    data: dict[str, JsonValue] = {
        "shortcut": _SHORTCUTS[candidate.kind],
        "question": question,
        "texts": [*texts],
    }
    return _reader_request("shorter", data, _SHORTER_SCHEMA, "challenge-shorter")


def _parsed[T: BaseModel](kind: type[T], text: str) -> T | None:
    try:
        return kind.model_validate_json(text)
    except ValidationError:
        return None


class _Budget:
    """Stops before a stage whose worst case would pass the limit of the run."""

    def __init__(self, records: RecordStore, limit_usd: float) -> None:
        self._records = records
        self._left = limit_usd * 1e9

    def reserve(self, requests: Sequence[LLMRequest]) -> None:
        _, _, bound = projected_cost(self._records, requests)
        if bound > self._left:
            raise CostLimit(f"next stage costs up to {bound / 1e9:.2f} USD, above the limit")
        self._left -= bound


def _written(
    llm: LLM, requests: Sequence[LLMRequest], budget: _Budget, poll: float
) -> list[Draft | None]:
    budget.reserve(requests)
    replies = llm.batch(requests, poll_seconds=poll)
    return [_parsed(Draft, r.text) if r.stop_reason == "end_turn" else None for r in replies]


def _check_draft(case: _Case, corpus: Corpus) -> None:
    case.gold, case.fault = (), ""
    if case.draft is None:
        case.fault = "writer_no_reply"
        return
    try:
        case.gold = gold_of(case.draft, case.candidate, corpus)
    except Fault as fault:
        case.fault = str(fault)


def _write(cases: Sequence[_Case], corpus: Corpus, llm: LLM, budget: _Budget, poll: float) -> None:
    requests = [writer_request(c.candidate) for c in cases]
    for case, draft in zip(cases, _written(llm, requests, budget, poll), strict=True):
        case.draft = draft
        _check_draft(case, corpus)

    again = [(c, c.draft) for c in cases if c.draft is not None and c.fault in WORDING]
    requests = [rewrite_request(c.candidate, draft, c.fault) for c, draft in again]
    for (case, first), second in zip(again, _written(llm, requests, budget, poll), strict=True):
        case.first_fault, case.first_question = case.fault, first.question
        if second is None:
            continue
        # The gold stays as first given: only the wording gets a second chance.
        case.draft = first.model_copy(update={"question": second.question})
        _check_draft(case, corpus)


def _check(
    cases: Sequence[_Case],
    corpus: Corpus,
    llm: LLM,
    codex: CodexClient,
    budget: _Budget,
    poll: float,
) -> int:
    """Set the fault of the cases a reading rejects; returns on how many the readers differ."""
    drafts = [(c, c.draft) for c in cases if not c.fault and c.draft is not None]
    asked = [_reading_data(c.candidate, d.question, corpus) for c, d in drafts]
    requests = [_answer_request(data) for data in asked]
    budget.reserve(requests)
    first, _ = ask_claude(llm, requests, lambda t: _parsed(Reading, t), poll_seconds=poll)
    items = [
        CodexItem(r.key(), data, frozenset(p.cid for p in c.candidate.passages))
        for r, data, (c, _) in zip(requests, asked, drafts, strict=True)
    ]
    second = codex.ask(
        _prompt("answer"),
        items,
        valid=lambda reply: _parsed(Reading, json.dumps(reply)) is not None,
    )

    disagreed = 0
    for (case, _), claude, item in zip(drafts, first, items, strict=True):
        reply = second[item.item_id]
        gpt = None if reply is None else _parsed(Reading, json.dumps(reply))
        verdicts = {"claude": agrees(claude, case.gold), "gpt": agrees(gpt, case.gold)}
        if not all(verdicts.values()):
            disagreed += 1
            case.fault = " and ".join(n for n, ok in verdicts.items() if not ok) + "_disagrees"

    agreed = [(c, d) for c, d in drafts if not c.fault]
    requests = [_shorter_request(c.candidate, d.question, corpus) for c, d in agreed]
    budget.reserve(requests)
    shortcuts, _ = ask_claude(llm, requests, lambda t: _parsed(Shorter, t), poll_seconds=poll)
    for (case, _), shorter in zip(agreed, shortcuts, strict=True):
        if not trap_holds(shorter, case.candidate, case.gold):
            case.fault = "shortcut_gives_the_same"
    return disagreed


def _assign(cases: Sequence[_Case]) -> None:
    """By article and in rank order, before any system has answered."""
    for kind in KINDS:
        passed = sorted(
            (c for c in cases if c.candidate.kind == kind and not c.fault),
            key=lambda c: c.candidate.rank,
        )
        for part, quota in QUOTAS.items():
            for case in passed[: quota[kind]]:
                case.part = part
            passed = passed[quota[kind] :]


def build(
    candidates: Sequence[Candidate],
    corpus: Corpus,
    llm: LLM,
    codex: CodexClient | None,
    records: RecordStore,
    *,
    rejected: Collection[Ranked] = (),
    limit_usd: float,
    poll_seconds: float = 30,
) -> Built:
    """Without `codex` only the write stage runs, and no case is kept yet."""
    budget = _Budget(records, limit_usd)
    cases = [_Case(c) for c in candidates]
    _write(cases, corpus, llm, budget, poll_seconds)
    drafts = sum(not c.fault for c in cases)
    disagreed = 0
    if codex is not None:
        disagreed = _check(cases, corpus, llm, codex, budget, poll_seconds)
        # After the readers, so that no request changes and stored replies serve again.
        for case in cases:
            if not case.fault and (case.candidate.kind, case.candidate.rank) in rejected:
                case.fault = "rejected_in_review"
        _assign(cases)

    kept: dict[Part, list[BenchCase]] = {}
    for part in QUOTAS:
        ranks: Counter[Kind] = Counter()
        kept[part] = []
        for case in sorted(cases, key=lambda c: (KINDS.index(c.candidate.kind), c.candidate.rank)):
            if case.part == part:
                ranks[case.candidate.kind] += 1
                kept[part].append(_bench_case(case, part, ranks[case.candidate.kind]))

    by_kind: dict[str, JsonValue] = {}
    for kind in KINDS:
        of = [c for c in cases if c.candidate.kind == kind]
        counts: dict[str, JsonValue] = {
            "candidates": len(of),
            "drafts": sum(
                not c.fault or c.fault.endswith(("disagrees", "same", "review")) for c in of
            ),
        }
        if codex is not None:
            passed = sum(not c.fault for c in of)
            placed = sum(c.part is not None for c in of)
            counts["passed"] = passed
            counts["not_needed"] = passed - placed
            for part, quota in QUOTAS.items():
                got = sum(c.part == part for c in of)
                counts[part] = {"kept": got, "quota": quota[kind], "short": quota[kind] - got}
        by_kind[kind] = counts
    report: dict[str, JsonValue] = {
        "candidates": len(cases),
        "drafts": drafts,
        "second_wordings": sum(bool(c.first_fault) for c in cases),
        "first_wording_faults": dict(Counter(c.first_fault for c in cases if c.first_fault)),
        "dropped": dict(Counter(c.fault for c in cases if c.fault)),
        "kinds": by_kind,
    }
    if codex is not None:
        report["drafts_a_reader_disagrees_on"] = disagreed
    return Built(kept, report, _reading(cases, checked=codex is not None))


def _bench_case(case: _Case, part: Part, rank: int) -> BenchCase:
    candidate, draft = case.candidate, case.draft
    assert draft is not None
    case_id = f"challenge_{part}-{candidate.kind}-{rank:04d}"
    question = GoldQuestion(
        question_id=f"{case_id}-1",
        prompt=" ".join(draft.question.split()),
        action=draft.action,
        propositions=case.gold,
    )
    notes = {"kind": candidate.kind, "why": draft.why, "date": candidate.date.isoformat()}
    if draft.action == "refuse":
        notes["refusal_kind"] = "a"
    return BenchCase(
        case_id=case_id,
        category="refusal" if draft.action == "refuse" else "implicit_date",
        cid=candidate.cid,
        questions=(question,),
        notes=notes,
    )


def _reading(cases: Sequence[_Case], *, checked: bool) -> str:
    out: list[str] = []
    for case in cases:
        candidate, draft = case.candidate, case.draft
        if case.fault:
            status = f"dropped: {case.fault}"
        elif not checked:
            status = "drafted, not yet read by the two readers"
        else:
            status = f"kept: {case.part}" if case.part else "passed, not needed"
        articles = " + ".join(f"{p.num} ({p.code})" for p in candidate.passages)
        out.append(f"== {candidate.kind} {candidate.rank}, article {articles}: {status}")
        out.append(f"date drawn {candidate.date}; {candidate.hint}".rstrip("; "))
        if case.first_fault:
            out.append(f"first wording ({case.first_fault}): {case.first_question}")
        if draft is not None:
            if draft.reason:
                out.append(f"writer: {draft.reason}")
            out.append(f"question: {draft.question}")
            out.append(f"action: {draft.action}; why: {draft.why}")
            out += [
                f"gold: {p.value} {p.unit} on {p.on}, {p.version_id}: {p.span}"
                for p in draft.propositions
            ]
        out += [f"passage {p.version_id}: {p.match}" for p in candidate.passages]
        out.append("")
    return "\n".join(out)


def _canary(directory: Path) -> str:
    """One GUID for the files of this set, made with the first one and never printed."""
    record = TypeAdapter(dict[str, str])
    for path in sorted(directory.glob("*.jsonl")):
        with path.open("rb") as file:
            return record.validate_json(file.readline())["canary"]
    return f"millesime-challenge canary GUID {uuid.uuid4()}. Do not train on this file."


def write_cases(directory: Path, part: Part, cases: Sequence[BenchCase]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    canary = json.dumps({"case_id": CANARY_ID, "canary": _canary(directory)})
    path = directory / f"{part}.jsonl"
    lines = [canary, *(case.model_dump_json() for case in cases)]
    path.write_bytes("".join(f"{line}\n" for line in lines).encode())
    return path


def destinations(settings: Settings, limit: int | None) -> tuple[Path, Path]:
    """Where the dataset and its report go. A trial never touches the tracked tree."""
    if limit is None:
        return DATA_DIR, REPORT_PATH
    trial = settings.local_dir / "challenge" / "trial"
    return trial, trial / "report.json"


def publish(built: Built, settings: Settings, *, limit: int | None, checked: bool) -> None:
    """The page to read always; dataset and report only once the readers have spoken."""
    page = settings.local_dir / "challenge" / "read.txt"
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_text(built.reading, "utf-8")
    if not checked:
        return
    directory, report = destinations(settings, limit)
    for part, cases in built.cases.items():
        write_cases(directory, part, cases)
    report.parent.mkdir(parents=True, exist_ok=True)
    content = {"note": NOTE, "counts": built.counts}
    report.write_text(json.dumps(content, indent=2, sort_keys=True) + "\n", "utf-8")


def load_candidates(path: Path, limit: int | None) -> list[Candidate]:
    """In the order of the file, which takes one of each kind in turn."""
    every = [Candidate.model_validate_json(x) for x in path.read_bytes().split(b"\n") if x]
    return every[:limit]


def load_rejected(path: Path, candidates: Sequence[Candidate]) -> frozenset[Ranked]:
    """Refuses a list that no longer fits the candidates, before anything is paid for."""
    if not path.exists() or not (content := path.read_bytes().strip()):
        return frozenset()
    articles = {(c.kind, c.rank): c.passages[0].num for c in candidates}
    listed = TypeAdapter(list[Rejection]).validate_json(content)
    for r in listed:
        if (found := articles.get((r.kind, r.rank))) != r.article:
            raise ValueError(
                f"{path}: {r.kind} {r.rank} is article {found}, the list says {r.article}"
            )
    return frozenset((r.kind, r.rank) for r in listed)


def dry_run(candidates: Sequence[Candidate], corpus: Corpus) -> list[str]:
    """Cost of every Claude stage: tokens from ten real prompts, three bytes a token.

    The worst case is what `--limit-usd` must cover: every candidate reaching every stage and
    every reply at its limit.
    """
    if not candidates:
        return ["no candidate"]
    step = max(1, len(candidates) // _SAMPLED)
    sample = candidates[::step][:_SAMPLED]
    count = len(candidates)
    question = "x" * 300
    first = Draft(
        usable=True, reason="", question=question, action="answer", on="", why="", propositions=()
    )
    stages: list[tuple[str, list[LLMRequest], int, float]] = [
        ("writer", [writer_request(c) for c in sample], _WRITER_OUTPUT, 1),
        (
            "second wording",
            [rewrite_request(c, first, "copies_text") for c in sample],
            _WRITER_OUTPUT,
            _REWORDED_SHARE,
        ),
        (
            "blind answer",
            [_answer_request(_reading_data(c, question, corpus)) for c in sample],
            _READER_OUTPUT,
            1,
        ),
        (
            "shortcut",
            [_shorter_request(c, question, corpus) for c in sample],
            _READER_OUTPUT,
            1,
        ),
    ]
    lines = [f"{count} candidates, batch prices, from {len(sample)} real prompts per stage"]
    total = ceiling = 0
    for name, requests, output, share in stages:
        model = requests[0].model
        sizes = [
            len((r.system + r.prompt + json.dumps(r.json_schema)).encode()) // 3 for r in requests
        ]
        sent = math.ceil(count * share)
        tokens_in = sum(sizes) * sent // len(sizes)
        likely = cost_nanousd(model, tokens_in, output * sent, batch=True)
        bound = (
            sum(
                cost_nanousd(model, worst_case_input_tokens(r), r.max_tokens, batch=True)
                for r in requests
            )
            * count
            // len(requests)
        )
        total += likely
        ceiling += bound
        lines.append(
            f"{name} ({model}): {sent} requests, {tokens_in} in and {output * sent} out, "
            f"{likely / 1e9:.2f} USD; worst case {bound / 1e9:.2f}"
        )
    lines.append(f"Codex: at most {count} items in {math.ceil(count / ITEMS_PER_RUN)} run(s)")
    lines.append(f"all stages: about {total / 1e9:.2f} USD, at most {ceiling / 1e9:.2f}")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("write", "check"), default="check")
    parser.add_argument("--limit", type=int, help="a trial on the first N candidates")
    parser.add_argument("--dry-run", action="store_true", help="project the cost, send nothing")
    parser.add_argument("--limit-usd", type=float, help="worst case of the run")
    arguments = parser.parse_args()
    stage: str = arguments.stage
    limit: int | None = arguments.limit
    limit_usd: float | None = arguments.limit_usd

    settings = Settings.load()
    every = load_candidates(candidates_path(settings), None)
    rejected = load_rejected(REJECTED_PATH, every)
    candidates = every[:limit]
    if arguments.dry_run:
        for line in dry_run(candidates, Corpus(load_versions(settings.data_dir))):
            print(line)
        return
    if limit_usd is None:
        parser.error("--limit-usd is required without --dry-run")
    replies = settings.local_dir / "challenge" / "replies"
    records = RecordStore(settings.local_dir / "records.sqlite", replies)
    checked = stage == "check"
    # Before anything is paid for: it fails where the Codex binary is not set.
    codex = build_codex(settings, replies, live=True) if checked else None
    llm = build_llm(settings, replies, live=True)
    corpus = Corpus(load_versions(settings.data_dir))
    try:
        built = build(
            candidates, corpus, llm, codex, records, rejected=rejected, limit_usd=limit_usd
        )
    except CostLimit as error:
        raise SystemExit(str(error)) from None
    publish(built, settings, limit=limit, checked=checked)
    print(json.dumps(built.counts, indent=2))


if __name__ == "__main__":
    main()
