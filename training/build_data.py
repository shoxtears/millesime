"""Write the training pairs: `python -m training.build_data --limit-usd X [--limit 30]`.

Questions come from `claude-haiku-5-5` in one batch and are recorded, so running it again with
the same corpus costs nothing and gives the same files.
"""

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import psycopg
from pydantic import BaseModel, ValidationError

from millesime.config import Settings
from millesime.llm import (
    LLM,
    LLMRequest,
    LLMResponse,
    RecordStore,
    SpendLedger,
    cost_nanousd,
    worst_case_input_tokens,
)
from millesime.retrieval.candidates import bm25_articles
from training.checks import problems
from training.passages import Passage, stored_passages
from training.selection import Choice, Material, Negative, Negatives, Search, Seeds, has_amount

MODEL = "claude-haiku-5-5"
STAGE = "training-data"
PAIRS = 3_200
"""A little above 3,000, to leave room for questions that fail a check."""
_MAX_TOKENS = 1_000
# Articles BM25 returns, of which the first 20 of the training part are used.
_SEARCH_DEPTH = 100
_NANO = 1_000_000_000

_HERE = Path(__file__).parent
_PROMPT_PATH = _HERE / "prompts" / "question.txt"
_STYLES = {
    "practitioner": "une question précise, comme un fiscaliste la poserait à un confrère.",
    "keywords": "une requête courte de mots-clés, sans phrase ni point d'interrogation.",
    "everyday": "les mots de tous les jours d'un contribuable, sans le terme juridique.",
    "situation": "une question qui part d'une situation concrète et inventée d'une personne "
    "ou d'une entreprise.",
}
_SCHEMA = {
    "type": "object",
    "properties": {"question": {"type": "string"}},
    "required": ["question"],
    "additionalProperties": False,
}


class Pair(BaseModel, frozen=True):
    question: str
    style: str
    cid: str
    version_id: str
    hash: str
    positive: str
    heldout: bool
    date: date
    negatives: tuple[Negative, ...]
    """None for a held-out article: its question is only searched for."""


class CorpusChunk(BaseModel, frozen=True):
    hash: str
    cid: str
    text: str


class _Reply(BaseModel):
    question: str


class CostLimit(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class Dataset:
    pairs: list[Pair]
    corpus: list[CorpusChunk]
    """Every chunk of a training article in force on `eval_date`."""
    eval_date: date
    requested: int
    dropped: Counter[str]
    responses: list[LLMResponse]


def request(choice: Choice, style: str, system: str) -> LLMRequest:
    passage = choice.passage
    # Without its first line the prefix no longer carries the article number.
    context = passage.prefix.partition("\n")[2]
    text = f"{context}\n{passage.body}".strip()
    return LLMRequest(
        model=MODEL,
        system=system,
        prompt=f"Style : {_STYLES[style]}\n\n<extrait>\n{text}\n</extrait>",
        max_tokens=_MAX_TOKENS,
        effort="low",
        json_schema=dict(_SCHEMA),
        stage=STAGE,
    )


def build(
    passages: Sequence[Passage],
    splits: Mapping[str, str],
    llm: LLM,
    search: Search,
    *,
    commit: str,
    pairs: int = PAIRS,
    limit: int | None = None,
    max_usd: float | None = None,
) -> Dataset:
    """`limit` keeps the first questions of the full run, to read before paying for the rest."""
    material = Material(passages, splits, Seeds(commit))
    choices = material.choose(pairs)[:limit]
    system = _PROMPT_PATH.read_text("utf-8")
    styles = [list(_STYLES)[i % len(_STYLES)] for i in range(len(choices))]
    requests = [request(c, style, system) for c, style in zip(choices, styles, strict=True)]
    if max_usd is not None and (bound := _worst_case(requests)) > max_usd * _NANO:
        raise CostLimit(f"up to {bound / _NANO:.3f} USD, above the limit of {max_usd} USD")
    responses = llm.batch(requests)

    negatives = Negatives(material, search)
    built: list[Pair] = []
    dropped: Counter[str] = Counter()
    for choice, style, response in zip(choices, styles, responses, strict=True):
        passage = choice.passage
        question = _question(response)
        if question is None:
            dropped["unreadable"] += 1
            continue
        if found := problems(question, passage.content, passage.num):
            dropped.update(found)
            continue
        built.append(
            Pair(
                question=question,
                style=style,
                cid=passage.cid,
                version_id=passage.version_id,
                hash=passage.hash,
                positive=passage.content,
                heldout=choice.heldout,
                date=choice.date,
                negatives=() if choice.heldout else tuple(negatives.of(choice, question)),
            )
        )
    corpus = {
        (p.hash, p.cid): CorpusChunk(hash=p.hash, cid=p.cid, text=p.content)
        for p in material.allowed
        if p.in_force(material.eval_date)
    }
    return Dataset(
        built,
        [corpus[key] for key in sorted(corpus)],
        material.eval_date,
        len(choices),
        dropped,
        responses,
    )


def lines(records: Sequence[BaseModel]) -> str:
    return "".join(f"{record.model_dump_json()}\n" for record in records)


def _worst_case(requests: Sequence[LLMRequest]) -> int:
    return sum(
        cost_nanousd(r.model, worst_case_input_tokens(r), r.max_tokens, batch=True)
        for r in requests
    )


def _question(response: LLMResponse) -> str | None:
    if response.stop_reason != "end_turn":
        return None
    try:
        return _Reply.model_validate_json(response.text).question.strip()
    except ValidationError:
        return None


def manifest(data: Dataset, commit: str, files: Mapping[str, str]) -> dict[str, object]:
    trained = [p for p in data.pairs if not p.heldout]
    held = [p for p in data.pairs if p.heldout]
    return {
        "protocol_commit": commit,
        "model": MODEL,
        "prompt_sha256": hashlib.sha256(_PROMPT_PATH.read_bytes()).hexdigest(),
        "sha256": {name: hashlib.sha256(t.encode()).hexdigest() for name, t in files.items()},
        "questions_requested": data.requested,
        "dropped": dict(sorted(data.dropped.items())),
        "pairs": {"training": len(trained), "held_out": len(held)},
        "articles": {
            "training": len({p.cid for p in trained}),
            "held_out": len({p.cid for p in held}),
        },
        "styles": dict(sorted(Counter(p.style for p in data.pairs).items())),
        "negatives": dict(sorted(Counter(n.kind for p in trained for n in p.negatives).items())),
        "without_amount": sum(not has_amount(p.positive.partition("\n")[2]) for p in data.pairs),
        "eval_date": data.eval_date.isoformat(),
        "eval_corpus_chunks": len(data.corpus),
        "cost_usd": sum(r.cost_nanousd for r in data.responses) / _NANO,
    }


def sample_report(data: Dataset) -> str:
    """The pairs as a person reads them, with what they cost and what 3,000 would."""
    count = len(data.responses)
    total = sum(r.cost_nanousd for r in data.responses)
    tokens_in = sum(r.input_tokens for r in data.responses)
    tokens_out = sum(r.output_tokens for r in data.responses)
    out = [
        f"{len(data.pairs)} pairs kept of {count} requested; dropped: {dict(data.dropped)}",
        f"tokens: {tokens_in} in, {tokens_out} out "
        f"(mean {tokens_in / count:.0f} and {tokens_out / count:.0f})",
        f"cost: {total / _NANO:.5f} USD; projected for 3,000: {total / count * 3000 / _NANO:.3f} "
        f"USD, for the {PAIRS} of the full run: {total / count * PAIRS / _NANO:.3f} USD",
        "",
    ]
    for number, pair in enumerate(data.pairs, 1):
        chunk = pair.positive[:300].replace("\n", " / ")
        out += [f"{number}. [{pair.style}] {pair.question}", f"   {chunk}", ""]
    return "\n".join(out)


def _splits(path: Path) -> dict[str, str]:
    with path.open(encoding="utf-8", newline="") as file:
        return {row["cid"]: row["split"] for row in csv.DictReader(file)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit-usd", type=float, required=True, help="worst case of the run")
    parser.add_argument("--limit", type=int, help="only the first questions")
    parser.add_argument("--pairs", type=int, default=PAIRS)
    parser.add_argument("--report", type=Path, help="write the pairs for reading")
    arguments = parser.parse_args()
    limit: int | None = arguments.limit
    report: Path | None = arguments.report

    settings = Settings.load()
    root = _HERE.parent
    committed = json.loads((root / "data/splits/manifest.json").read_bytes())
    commit: str = committed["protocol_commit"]
    llm = LLM(
        mode="live",
        ledger=SpendLedger(settings.local_dir / "spend.sqlite"),
        records=RecordStore(settings.local_dir / "records.sqlite", settings.recordings_dir),
    )
    with psycopg.connect(settings.database_url, autocommit=True) as conn:

        def search(question: str, on: date) -> list[str]:
            return [h.hex() for h, _ in bm25_articles(conn, question, on, _SEARCH_DEPTH)]

        try:
            data = build(
                stored_passages(conn),
                _splits(root / "data/splits/articles.csv"),
                llm,
                search,
                commit=commit,
                pairs=arguments.pairs,
                limit=limit,
                max_usd=arguments.limit_usd,
            )
        except CostLimit as error:
            sys.exit(str(error))
    out = settings.local_dir / "training" / ("sample" if limit else "")
    out.mkdir(parents=True, exist_ok=True)
    files = {"pairs.jsonl": lines(data.pairs), "corpus.jsonl": lines(data.corpus)}
    for name, text in files.items():
        (out / name).write_text(text, "utf-8")
    summary = manifest(data, commit, files)
    print(json.dumps(summary, indent=2))
    if report is not None:
        report.write_text(sample_report(data), "utf-8")
    if limit is None:
        (_HERE / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", "utf-8")


if __name__ == "__main__":
    main()
