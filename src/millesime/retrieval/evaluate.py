"""Recall and latency of every arm: `python -m millesime.retrieval.evaluate --split dev`.

FiscalQA original is always measured; the dev cases of the benchmark join it once
`data/bench/dev.jsonl` exists. Every dated arm is given the gold date, so that the numbers
measure retrieval and not the reading of dates. Each invocation records the arms it was
asked for and leaves the other entries of the report as they are.
"""

import argparse
import hashlib
import subprocess
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import psycopg
from pydantic import JsonValue

from millesime.bench.masking import load_annotations, wording_of
from millesime.config import Settings
from millesime.data.corpus import QUESTIONS_PATH, load_questions
from millesime.evals.aggregate import RankedVersion, Rankings, recall_at_k
from millesime.evals.runs import RunManifest, load_split, write_run
from millesime.index.embed import Embedder, load_embedder
from millesime.index.report import update_report
from millesime.index.spec import SPECS
from millesime.quantities import Unit
from millesime.retrieval.arms import ARMS, build
from millesime.retrieval.hits import Retriever
from millesime.retrieval.rerank import RERANKER, REVISION, CrossEncoderReranker, Reranker
from millesime.schema import BenchCase, GoldProposition, GoldQuestion

REPORT_PATH = Path("reports/retrieval_dev.json")

_CUTS = (1, 5, 10)
_WARM_UP = 5
_NEEDS_EMBEDDER = ("static-dense", "dense", "hybrid", "hybrid+rerank")


@dataclass(frozen=True, slots=True)
class Query:
    """One question on one gold date, with the version it should bring up."""

    question_id: str
    prompt: str
    on: date
    cid: str
    version_id: str
    stratum: str


def rank(retriever: Retriever, queries: Sequence[Query]) -> Rankings:
    return {
        (query.question_id, query.on): [
            RankedVersion(cid=hit.cid, version_id=hit.version_id)
            for hit in retriever.search(query.prompt, query.on, max(_CUTS))
        ]
        for query in queries
    }


def recall_table(queries: Sequence[Query], rankings: Rankings) -> dict[str, dict[str, JsonValue]]:
    """Per stratum and overall: article and version recall at each cut."""
    cases = _cases(queries)
    strata: dict[str, set[str]] = {"all": {case.case_id for case in cases}}
    for query in queries:
        strata.setdefault(query.stratum, set()).add(query.question_id)
    table: dict[str, dict[str, JsonValue]] = {}
    for stratum, members in strata.items():
        of = [case for case in cases if case.case_id in members]
        row: dict[str, JsonValue] = {}
        for k in _CUTS:
            overall = recall_at_k(of, rankings, k).overall
            for kind, counted in (("article", overall.article), ("version", overall.version)):
                row[f"{kind}@{k}"] = {"found": counted.numerator, "of": counted.denominator}
        table[stratum] = row
    return table


def percentiles(seconds: Sequence[float]) -> dict[str, float]:
    p50, p95 = np.percentile(np.asarray(seconds), [50, 95])
    return {"p50": round(float(p50), 4), "p95": round(float(p95), 4)}


def latency(retriever: Retriever, queries: Sequence[Query]) -> dict[str, float]:
    """Warm: the first searches, repeated, are not counted."""
    for query in queries[:_WARM_UP]:
        retriever.search(query.prompt, query.on, max(_CUTS))
    seconds: list[float] = []
    for query in queries:
        started = time.perf_counter()
        retriever.search(query.prompt, query.on, max(_CUTS))
        seconds.append(time.perf_counter() - started)
    return percentiles(seconds)


def fiscalqa_queries(data_dir: Path) -> list[Query]:
    annotations = load_annotations()
    return [
        Query(
            question_id=question.qid,
            prompt=question.prompt,
            on=question.date_anchor,
            cid=question.article_cid,
            version_id=question.version_id,
            stratum="names the article" if annotations.get(wording_of(question)) else "does not",
        )
        for question in load_questions(data_dir)
    ]


def dev_queries(cases: Sequence[BenchCase]) -> list[Query]:
    """One query per gold proposition: a comparison asks its question on both dates."""
    return [
        Query(
            question_id=question.question_id,
            prompt=question.prompt,
            on=proposition.on,
            cid=proposition.cid,
            version_id=proposition.version_id,
            stratum=case.category,
        )
        for case in cases
        for question in case.questions
        for proposition in question.propositions
    ]


def _cases(queries: Sequence[Query]) -> list[BenchCase]:
    """One case per question, in the shape `recall_at_k` reads: only dates and ids matter."""
    by_question: dict[str, list[Query]] = {}
    for query in queries:
        by_question.setdefault(query.question_id, []).append(query)
    return [
        BenchCase(
            case_id=question_id,
            # Any category with one question; the strata are cut outside recall_at_k.
            category="implicit_date",
            cid=None,
            questions=(
                GoldQuestion(
                    question_id=question_id,
                    prompt=of[0].prompt,
                    action="answer",
                    propositions=tuple(
                        GoldProposition(
                            on=query.on,
                            cid=query.cid,
                            version_id=query.version_id,
                            subject="",
                            condition="",
                            value="",
                            unit=Unit.EUR,
                            span="",
                            span_start=0,
                            span_end=0,
                        )
                        for query in of
                    ),
                ),
            ),
            notes={},
        )
        for question_id, of in by_question.items()
    ]


@dataclass(frozen=True, slots=True)
class _Dataset:
    name: str
    queries: list[Query]
    source: Path


def _datasets(split: str, data_dir: Path) -> list[_Dataset]:
    datasets = [
        _Dataset("fiscalqa_original", fiscalqa_queries(data_dir), data_dir / QUESTIONS_PATH)
    ]
    cases = Path(f"data/bench/{split}.jsonl")
    if cases.exists():
        datasets.append(_Dataset(split, dev_queries(load_split(split)), cases))
    return datasets


def _git(*arguments: str) -> str:
    command = ["git", *arguments]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()


def _record(
    dataset: _Dataset,
    arm: str,
    models: tuple[str, ...],
    templates: str,
    rankings: Rankings,
    timing: dict[str, float],
) -> str:
    now = datetime.now(UTC)
    slug = "-".join(m.split("/")[-1].split("@")[0] for m in models) or "no-model"
    manifest = RunManifest(
        run_id=f"retrieval-{now:%Y%m%dT%H%M%S}-{dataset.name}-{arm}-{slug}",
        created_at=now,
        git_commit=_git("rev-parse", "HEAD"),
        git_dirty=bool(_git("status", "--porcelain", "--", "src", "migrations")),
        dataset_sha256={
            dataset.source.name: hashlib.sha256(dataset.source.read_bytes()).hexdigest()
        },
        arm=arm,
        model_ids=models,
        prompts_hash=hashlib.sha256(templates.encode()).hexdigest(),
        seed=0,
        split=dataset.name,
        cost_nano_usd=0,
        latency_p50_s=timing["p50"],
        latency_p95_s=timing["p95"],
    )
    items: list[dict[str, JsonValue]] = [
        {
            "question_id": query.question_id,
            "stratum": query.stratum,
            "on": query.on.isoformat(),
            "gold": [query.cid, query.version_id],
            "ranked": [[r.cid, r.version_id] for r in rankings[query.question_id, query.on]],
        }
        for query in dataset.queries
    ]
    write_run(manifest, items)
    return manifest.run_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="dev", choices=("dev", "calibration"))
    parser.add_argument("--arms", nargs="+", default=list(ARMS[:-1]), choices=ARMS)
    parser.add_argument("--embedders", nargs="+", default=list(SPECS))
    parser.add_argument("--latency-queries", type=int, default=100)
    arguments = parser.parse_args()
    settings = Settings.load()
    datasets = _datasets(arguments.split, settings.data_dir)
    # Spread over the whole set, which is ordered by article.
    questions = datasets[0].queries
    count: int = min(arguments.latency_queries, len(questions))
    sample = [questions[i * len(questions) // count] for i in range(count)]
    reranker: Reranker | None = None
    embedders: dict[str, Embedder] = {}

    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        for arm in arguments.arms:
            needs_embedder = arm in _NEEDS_EMBEDDER or arm == "hybrid+rerank+tuned"
            for name in arguments.embedders if needs_embedder else [None]:
                if name is not None and name not in embedders:
                    embedders[name] = load_embedder(name)
                embedder = embedders[name] if name is not None else None
                models: tuple[str, ...] = (embedder.key,) if embedder else ()
                if "rerank" in arm:
                    reranker = reranker or CrossEncoderReranker(settings.local_dir)
                    models += (f"{RERANKER}@{REVISION[:8]}",)
                retriever = build(
                    arm, conn, embedder=embedder, reranker=reranker, today=settings.today
                )
                label = f"{arm} [{embedder.key}]" if embedder else arm
                timing = latency(retriever, sample)
                spec = SPECS.get(name or "")
                templates = spec.query_template + spec.document_template if spec else ""
                for dataset in datasets:
                    rankings = rank(retriever, dataset.queries)
                    table = recall_table(dataset.queries, rankings)
                    run_id = _record(dataset, arm, models, templates, rankings, timing)
                    update_report(
                        f"{dataset.name}: {label}",
                        {"run_id": run_id, "latency_s": {**timing}, "recall": {**table}},
                        REPORT_PATH,
                    )
                    print(dataset.name, label, timing, _line(table), flush=True)


def _line(table: dict[str, dict[str, JsonValue]]) -> str:
    shown = ("article@1", "article@5", "article@10", "version@5")
    return " | ".join(
        f"{stratum}: "
        + " ".join(
            f"{key}={value['found']}/{value['of']}"
            for key in shown
            if isinstance(value := row[key], dict)
        )
        for stratum, row in table.items()
    )


if __name__ == "__main__":
    main()
