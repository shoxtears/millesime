"""Write the cases and keep those that two blind readings confirm:
`python -m millesime.challenge.build --split dev --limit N --limit-usd X [--dry-run]`.

The writer words a case and its gold from the material. A program checks it, two readers of
two vendors answer it without seeing the gold, and a last reading that takes the shortcut must
come out elsewhere. The report holds counts, never a text.
"""

import argparse
import json
import uuid
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, JsonValue, TypeAdapter, ValidationError

from millesime.bench.codex_cli import CodexClient, CodexItem
from millesime.bench.masking import (
    ask_claude,
    build_codex,
    build_llm,
    projected_cost,
    update_report,
)
from millesime.challenge.checks import (
    Draft,
    Fault,
    Reading,
    Shorter,
    agrees,
    gold_of,
    trap_holds,
)
from millesime.challenge.select import (
    KINDS,
    QUOTAS,
    Candidate,
    Corpus,
    Kind,
    Part,
    candidates_path,
)
from millesime.config import Settings
from millesime.data.corpus import load_versions
from millesime.evals.runs import CANARY_ID
from millesime.llm import LLM, LLMRequest, RecordStore, cost_nanousd
from millesime.schema import BenchCase, GoldProposition, GoldQuestion

WRITER = "claude-opus-5-6"
READER = "claude-sonnet-5-6"
DATA_DIR = Path("data/challenge")
REPORT_PATH = Path("reports/challenge_validation.json")
_PROMPTS = Path(__file__).parent / "prompts"
_WRITER_TOKENS = 6_000
_READER_TOKENS = 2_000
# What the projection assumes for a reply, thinking included.
_ASSUMED_OUTPUT = 2_000
_SAMPLED = 10
_FULL_TEXT_CHARS = 12_000
_UNITS = ["%", "EUR", "F", "an", "mois", "jour", "h"]
_SHORTCUTS: dict[Kind, str] = {
    "boundary": "Take the version that applies on the other side of the change from the date.",
    "transitional": "Apply the version in force on the date from its first day to everyone, "
    "without heeding any date or population the article itself states.",
    "two_articles": "Read only this article; never open an article that it names.",
    "exception": "Apply the general rule and pay no heed to any exception.",
    "false_premise": "Take every fact the question states as true, and answer from it.",
}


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


@dataclass
class Built:
    cases: list[BenchCase] = field(default_factory=list[BenchCase])
    counts: dict[str, JsonValue] = field(default_factory=dict[str, JsonValue])


@dataclass
class _Drafted:
    candidate: Candidate
    draft: Draft
    gold: tuple[GoldProposition, ...]


def _prompt(name: str) -> str:
    return (_PROMPTS / f"{name}.txt").read_text("utf-8").strip()


def writer_request(candidate: Candidate) -> LLMRequest:
    material: dict[str, JsonValue] = {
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
    return LLMRequest(
        model=WRITER,
        system=_prompt("write"),
        prompt=json.dumps(material, ensure_ascii=False),
        max_tokens=_WRITER_TOKENS,
        effort="medium",
        json_schema=_DRAFT_SCHEMA,
        stage="challenge-write",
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


def _reading_data(drafted: _Drafted, corpus: Corpus) -> dict[str, JsonValue]:
    return {
        "question": drafted.draft.question,
        "texts": [*_texts(drafted.candidate, corpus)],
    }


def _shorter_request(drafted: _Drafted, corpus: Corpus) -> LLMRequest:
    texts = _texts(drafted.candidate, corpus)
    if drafted.candidate.kind == "two_articles":
        texts = texts[:1]
    data: dict[str, JsonValue] = {
        "shortcut": _SHORTCUTS[drafted.candidate.kind],
        "question": drafted.draft.question,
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


def _drafts(
    candidates: Sequence[Candidate],
    corpus: Corpus,
    llm: LLM,
    budget: _Budget,
    dropped: Counter[str],
    poll: float,
) -> list[_Drafted]:
    requests = [writer_request(c) for c in candidates]
    budget.reserve(requests)
    found: list[_Drafted] = []
    replies = llm.batch(requests, poll_seconds=poll)
    for candidate, reply in zip(candidates, replies, strict=True):
        draft = _parsed(Draft, reply.text) if reply.stop_reason == "end_turn" else None
        if draft is None:
            dropped["writer_no_reply"] += 1
            continue
        try:
            found.append(_Drafted(candidate, draft, gold_of(draft, candidate, corpus)))
        except Fault as fault:
            dropped[str(fault)] += 1
    return found


def build(
    candidates: Sequence[Candidate],
    corpus: Corpus,
    llm: LLM,
    codex: CodexClient,
    records: RecordStore,
    *,
    split: Part,
    limit_usd: float,
    poll_seconds: float = 30,
) -> Built:
    """`candidates` belong to one part and are in rank order."""
    budget = _Budget(records, limit_usd)
    dropped: Counter[str] = Counter()
    drafts = _drafts(candidates, corpus, llm, budget, dropped, poll_seconds)

    asked = [_reading_data(d, corpus) for d in drafts]
    requests = [
        _reader_request("answer", data, _READING_SCHEMA, "challenge-answer") for data in asked
    ]
    budget.reserve(requests)
    first, _ = ask_claude(
        llm, requests, lambda text: _parsed(Reading, text), poll_seconds=poll_seconds
    )
    items = [
        CodexItem(r.key(), data, frozenset(p.cid for p in d.candidate.passages))
        for r, data, d in zip(requests, asked, drafts, strict=True)
    ]
    second = codex.ask(
        _prompt("answer"),
        items,
        valid=lambda reply: _parsed(Reading, json.dumps(reply)) is not None,
    )

    agreed: list[_Drafted] = []
    disagreed = 0
    for drafted, claude, item in zip(drafts, first, items, strict=True):
        reply = second[item.item_id]
        gpt = None if reply is None else _parsed(Reading, json.dumps(reply))
        verdicts = {"claude": agrees(claude, drafted.gold), "gpt": agrees(gpt, drafted.gold)}
        if all(verdicts.values()):
            agreed.append(drafted)
            continue
        disagreed += 1
        dropped[" and ".join(n for n, ok in verdicts.items() if not ok) + "_disagrees"] += 1

    requests = [_shorter_request(d, corpus) for d in agreed]
    budget.reserve(requests)
    shortcuts, _ = ask_claude(
        llm, requests, lambda text: _parsed(Shorter, text), poll_seconds=poll_seconds
    )
    passed: list[_Drafted] = []
    for drafted, shorter in zip(agreed, shortcuts, strict=True):
        if trap_holds(shorter, drafted.candidate, drafted.gold):
            passed.append(drafted)
        else:
            dropped["shortcut_gives_the_same"] += 1

    result = Built()
    by_kind: dict[str, JsonValue] = {}
    for kind in KINDS:
        of = [d for d in passed if d.candidate.kind == kind]
        kept = of[: QUOTAS[split]]
        result.cases += [_case(d, split, n) for n, d in enumerate(kept, 1)]
        by_kind[kind] = {
            "candidates": sum(c.kind == kind for c in candidates),
            "kept": len(kept),
            "quota": QUOTAS[split],
            "not_needed": len(of) - len(kept),
        }
    result.counts = {
        "candidates": len(candidates),
        "drafts": len(drafts),
        "drafts_a_reader_disagrees_on": disagreed,
        "dropped": dict(dropped.items()),
        "kinds": by_kind,
    }
    return result


def _case(drafted: _Drafted, split: Part, rank: int) -> BenchCase:
    candidate, draft = drafted.candidate, drafted.draft
    case_id = f"challenge_{split}-{candidate.kind}-{rank:04d}"
    question = GoldQuestion(
        question_id=f"{case_id}-1",
        prompt=" ".join(draft.question.split()),
        action=draft.action,
        propositions=drafted.gold,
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


def _canary(directory: Path) -> str:
    """One GUID for the files of this set, made with the first one and never printed."""
    record = TypeAdapter(dict[str, str])
    for path in sorted(directory.glob("*.jsonl")):
        with path.open("rb") as file:
            return record.validate_json(file.readline())["canary"]
    return f"millesime-challenge canary GUID {uuid.uuid4()}. Do not train on this file."


def write_cases(directory: Path, split: Part, cases: Sequence[BenchCase]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    canary = json.dumps({"case_id": CANARY_ID, "canary": _canary(directory)})
    path = directory / f"{split}.jsonl"
    lines = [canary, *(case.model_dump_json() for case in cases)]
    path.write_bytes("".join(f"{line}\n" for line in lines).encode())
    return path


def load_candidates(path: Path, split: Part, limit: int | None) -> list[Candidate]:
    every = [Candidate.model_validate_json(x) for x in path.read_bytes().split(b"\n") if x]
    return [c for c in every if c.part == split][:limit]


def dry_run(candidates: Sequence[Candidate]) -> list[str]:
    """The writer's cost from ten real prompts spread over the list; three bytes a token."""
    step = max(1, len(candidates) // _SAMPLED)
    sample = [writer_request(c) for c in candidates[::step][:_SAMPLED]]
    if not sample:
        return ["no candidate"]
    sizes = [len((r.system + r.prompt + json.dumps(r.json_schema)).encode()) // 3 for r in sample]
    count = len(candidates)
    tokens_in = sum(sizes) * count // len(sizes)
    tokens_out = _ASSUMED_OUTPUT * count
    likely = cost_nanousd(WRITER, tokens_in, tokens_out, batch=True)
    ceiling = cost_nanousd(WRITER, tokens_in, _WRITER_TOKENS * count, batch=True)
    return [
        f"writer {WRITER}, batch: {count} requests, from {len(sample)} prompts",
        f"about {tokens_in} tokens in and {tokens_out} out "
        f"({_ASSUMED_OUTPUT} assumed for a reply): {likely / 1e9:.2f} USD",
        f"with every reply at its limit of {_WRITER_TOKENS} tokens: {ceiling / 1e9:.2f} USD",
    ]


def _corpus(settings: Settings) -> Corpus:
    return Corpus(load_versions(settings.data_dir))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=("dev", "eval"))
    parser.add_argument("--limit", type=int, help="first N candidates of the split")
    parser.add_argument("--dry-run", action="store_true", help="project the cost, send nothing")
    parser.add_argument("--limit-usd", type=float, help="worst case of the run")
    arguments = parser.parse_args()
    split: Part = arguments.split
    limit: int | None = arguments.limit
    limit_usd: float | None = arguments.limit_usd

    settings = Settings.load()
    candidates = load_candidates(candidates_path(settings), split, limit)
    if arguments.dry_run:
        for line in dry_run(candidates):
            print(line)
        return
    if limit_usd is None:
        parser.error("--limit-usd is required without --dry-run")
    replies = settings.local_dir / "challenge" / "replies"
    records = RecordStore(settings.local_dir / "records.sqlite", replies)
    # Before anything is paid for: it fails where the Codex binary is not set.
    codex = build_codex(settings, replies, live=True)
    llm = build_llm(settings, replies, live=True)
    try:
        result = build(
            candidates,
            _corpus(settings),
            llm,
            codex,
            records,
            split=split,
            limit_usd=limit_usd,
        )
    except CostLimit as error:
        raise SystemExit(str(error)) from None
    write_cases(DATA_DIR, split, result.cases)
    update_report(split, result.counts, REPORT_PATH)
    print(json.dumps(result.counts, indent=2))


if __name__ == "__main__":
    main()
