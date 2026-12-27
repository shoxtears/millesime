"""Recall and latency of every arm: `python -m millesime.retrieval.evaluate --split dev`.

With `dev` or `calibration`, FiscalQA original is measured too, and the cases of the split
once its file exists. `test` and `fiscalqa_masked` run alone and once: list the arms with
`--write-confirmatory`, commit `data/confirmatory.json`, then pass `--reason`. Results come
from the cache of `millesime.retrieval.cache`; `--refresh` computes and times them again.
Every dated arm is given the gold date, so that the numbers
measure retrieval and not the reading of dates. Each invocation records the arms it was
asked for and leaves the other entries of the report as they are.
"""

import argparse
import hashlib
import subprocess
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
from millesime.evals.confirmatory import (
    CONFIRMATORY_PATH,
    Refused,
    RetrievalConfiguration,
    add_listed,
    require_permission,
)
from millesime.evals.runs import (
    RunManifest,
    load_split,
    open_masked_set,
    open_test_set,
    write_run,
)
from millesime.index.embed import Embedder, load_embedder
from millesime.index.report import update_report
from millesime.index.spec import SPECS, EmbedderSpec
from millesime.quantities import Unit
from millesime.retrieval.arms import ARMS
from millesime.retrieval.cache import CachedRetriever, cached
from millesime.retrieval.candidates import Connection, MissingVectors, require_vectors
from millesime.retrieval.hits import Retriever
from millesime.retrieval.rerank import CrossEncoderReranker, Reranker
from millesime.schema import BenchCase, GoldProposition, GoldQuestion

REPORT_PATH = Path("reports/retrieval_dev.json")

_CUTS = (1, 5, 10)
_WARM_UP = 5
_WITHOUT_EMBEDDER = ("regex-lookup", "bm25")
_CLOSED = ("test", "fiscalqa_masked")
_STRATA = {"named": "names the article", "never_named": "does not"}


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
    sha256: str | None = None
    """Of `source` as it was read; a record takes it from the file when it is not given."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True, slots=True)
class RepositoryState:
    commit: str
    dirty: bool


def repository_state(root: Path = Path(".")) -> RepositoryState:
    """What a run record names. `runs/` and `reports/` are what runs write themselves."""
    changed = _git(root, "status", "--porcelain", "--", ".", ":(exclude)runs", ":(exclude)reports")
    return RepositoryState(commit=_git(root, "rev-parse", "HEAD"), dirty=bool(changed))


def _datasets(split: str, data_dir: Path, root: Path) -> list[_Dataset]:
    questions = data_dir / QUESTIONS_PATH
    queries = fiscalqa_queries(data_dir)
    datasets = [_Dataset("fiscalqa_original", queries, questions, _sha256(questions))]
    cases = root / "data" / "bench" / f"{split}.jsonl"
    if cases.exists():
        read = _sha256(cases)
        datasets.append(_Dataset(split, dev_queries(load_split(split, root=root)), cases, read))
    return datasets


def _git(root: Path, *arguments: str) -> str:
    command = ["git", "-C", str(root), *arguments]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()


def open_datasets(
    conn: Connection,
    split: str,
    runs: Sequence[tuple[RetrievalConfiguration, str | None]],
    reason: str | None,
    data_dir: Path,
    *,
    root: Path = Path("."),
) -> list[_Dataset]:
    """The sets of an invocation. Every arm is checked for vectors before any set is read."""
    for configuration, name in runs:
        if configuration.embedder is not None:
            model = name or configuration.embedder.rsplit("@", 1)[0]
            require_vectors(conn, configuration.embedder, model)
    if split not in _CLOSED:
        return _datasets(split, data_dir, root)
    queries = closed_queries(split, [c for c, _ in runs], reason, root=root)
    source = root / "data" / "bench" / f"{split}.jsonl"
    return [_Dataset(split, queries, source, _sha256(source))]


def configurations(
    arms: Sequence[str], embedders: Sequence[str]
) -> list[tuple[RetrievalConfiguration, str | None]]:
    """Each arm once per embedder it uses, with the name to load that embedder by."""
    runs: list[tuple[RetrievalConfiguration, str | None]] = []
    for arm in arms:
        for name in [None] if arm in _WITHOUT_EMBEDDER else embedders:
            key = None
            if arm.endswith("+tuned") and (name in SPECS or not Path(str(name)).is_dir()):
                raise ValueError(
                    f"the arm {arm!r} needs a local model directory in --embedders, not {name!r}"
                )
            if name is not None:
                key = (SPECS.get(name) or EmbedderSpec(name=name, revision=None)).key
            reranker = CrossEncoderReranker.key if "rerank" in arm else None
            runs.append((RetrievalConfiguration(arm=arm, embedder=key, reranker=reranker), name))
    return runs


def closed_run_id(configuration: RetrievalConfiguration, split: str, moment: str) -> str:
    """Ends with the configuration, which is how a finished run of it is found again."""
    return f"retrieval-{moment}-{split}-{configuration.arm}-{configuration.digest}"


def closed_queries(
    split: str,
    runs: Sequence[RetrievalConfiguration],
    reason: str | None,
    *,
    root: Path = Path("."),
) -> list[Query]:
    """The questions of a confirmatory set, after every arm is found permitted."""
    require_permission(
        "retrieval",
        [(c, f"retrieval-*-{split}-*-{c.digest}") for c in runs],
        reason,
        root=root,
    )
    assert reason is not None
    if split == "test":
        return dev_queries(open_test_set(reason, root=root))
    return [
        Query(
            question_id=question.qid,
            prompt=question.masked_prompt,
            on=question.date,
            cid=question.article_cid,
            version_id=question.version_id,
            stratum=_STRATA[question.stratum],
        )
        for question in open_masked_set(reason, root=root)
    ]


def _record(
    dataset: _Dataset,
    arm: str,
    models: tuple[str, ...],
    templates: str,
    rankings: Rankings,
    timing: dict[str, float],
    *,
    configuration: RetrievalConfiguration | None = None,
    state: RepositoryState | None = None,
    root: Path = Path("."),
) -> str:
    """`configuration` names the run of a closed set."""
    state = state or repository_state(root)
    now = datetime.now(UTC)
    moment = f"{now:%Y%m%dT%H%M%S}"
    slug = "-".join(m.split("/")[-1].split("@")[0] for m in models) or "no-model"
    run_id = (
        closed_run_id(configuration, dataset.name, moment)
        if configuration and dataset.name in _CLOSED
        else f"retrieval-{moment}-{dataset.name}-{arm}-{slug}"
    )
    manifest = RunManifest(
        run_id=run_id,
        created_at=now,
        git_commit=state.commit,
        git_dirty=state.dirty,
        dataset_sha256={dataset.source.name: dataset.sha256 or _sha256(dataset.source)},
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
    write_run(manifest, items, root=root)
    return manifest.run_id


def _sample(queries: Sequence[Query], count: int) -> list[Query]:
    """Spread over the whole set, which may be ordered by article."""
    size = min(count, len(queries))
    return [queries[i * len(queries) // size] for i in range(size)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="dev", choices=("dev", "calibration", *_CLOSED))
    parser.add_argument("--arms", nargs="+", default=list(ARMS[:-1]), choices=ARMS)
    parser.add_argument("--embedders", nargs="+", default=list(SPECS))
    parser.add_argument("--latency-queries", type=int, default=100)
    parser.add_argument("--refresh", action="store_true", help="compute and time again")
    parser.add_argument("--reason", help="why a closed set is read; goes to the access log")
    parser.add_argument(
        "--write-confirmatory",
        action="store_true",
        help=f"add these arms to {CONFIRMATORY_PATH} and stop",
    )
    arguments = parser.parse_args()
    try:
        runs = configurations(arguments.arms, arguments.embedders)
    except ValueError as error:
        parser.error(str(error))
    if arguments.write_confirmatory:
        for configuration, _ in runs:
            state = "added to" if add_listed("retrieval", configuration) else "already in"
            print(f"{configuration.model_dump_json()} {state} {CONFIRMATORY_PATH}")
        return
    settings = Settings.load()
    split: str = arguments.split
    closed = split in _CLOSED
    # Taken before the work: a commit made while it runs is not what it ran.
    state = repository_state()
    count: int = arguments.latency_queries
    reranker: Reranker | None = None
    embedders: dict[str, Embedder] = {}

    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        try:
            datasets = open_datasets(conn, split, runs, arguments.reason, settings.data_dir)
        except (Refused, MissingVectors) as refusal:
            raise SystemExit(f"refused: {refusal}") from None
        vector_digests: dict[str, str] = {}
        for configuration, name in runs:
            if name is not None and name not in embedders:
                embedders[name] = load_embedder(name)
            if configuration.reranker is not None:
                reranker = reranker or CrossEncoderReranker(settings.local_dir)
            retriever: CachedRetriever = cached(
                configuration.arm,
                conn,
                path=settings.local_dir / "retrieval_cache.sqlite",
                embedder=embedders[name] if name is not None else None,
                reranker=reranker,
                today=settings.today,
                refresh=arguments.refresh,
                vector_digests=vector_digests,
            )
            retriever.warm_up(
                [(q.prompt, q.on) for q in datasets[0].queries[:_WARM_UP]], max(_CUTS)
            )
            embedder = configuration.embedder
            label = f"{configuration.arm} [{embedder}]" if embedder else configuration.arm
            for dataset in datasets:
                rankings = rank(retriever, dataset.queries)
                timing = percentiles(
                    [
                        retriever.timed(q.prompt, q.on, max(_CUTS))[1]
                        for q in _sample(dataset.queries, count)
                    ]
                )
                spec = SPECS.get(name or "")
                run_id = _record(
                    dataset,
                    configuration.arm,
                    tuple(m for m in (configuration.embedder, configuration.reranker) if m),
                    spec.query_template + spec.document_template if spec else "",
                    rankings,
                    timing,
                    configuration=configuration,
                    state=state,
                )
                if closed:
                    # Nothing to tune on leaves a confirmatory run.
                    print(run_id, f"{len(dataset.queries)} questions", flush=True)
                    continue
                table = recall_table(dataset.queries, rankings)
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
