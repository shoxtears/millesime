"""Run one system over a split or FiscalQA original and record it.

`python -m millesime.agent.evaluate --system agent --split dev [--limit N] [--dry-run]`

`--dry-run` sends nothing: it builds the answer prompt of 5 questions and projects the cost.

The test split runs once per configuration: list the configuration with
`--write-confirmatory`, commit `data/confirmatory.json`, then run with `--split test
--reason "..."`. Its console output and its stored items hold no question text.
Only sample 0 is judged. A second sample serves the agreement features of the gate, its cost and
its latency: its record says `judged: false` and holds no score.
The gate of each system with a safety layer is listed there first (`millesime.report`).
`--first-cases 150` is the named share of the split that the larger model runs.
"""

import argparse
import hashlib
import json
import subprocess
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Protocol

import numpy as np
import psycopg
from pydantic import BaseModel, JsonValue

from millesime.agent.closed import closed_book
from millesime.agent.common import DEPTH, MODEL, PASSAGES, Articles
from millesime.agent.confirmatory import (
    CONFIRMATORY_PATH,
    EXPLORATORY,
    Configuration,
    Refused,
    listed_gate,
    open_confirmatory,
    permit_challenge,
    redact,
    run_id,
    write_confirmatory,
)
from millesime.agent.current_text import TEXTS_OF, CurrentText, CurrentTextTold
from millesime.agent.graph import COST_LIMIT_USD, MAX_CALLS, agent
from millesime.agent.outcome import Outcome, Step, System
from millesime.agent.prompts import closed_book as closed_book_prompt
from millesime.agent.prompts import evidence as evidence_prompt
from millesime.agent.prompts import plan as plan_prompt
from millesime.agent.prompts import prompts_hash
from millesime.agent.single import single_pass
from millesime.answer import prompt as answer_prompt
from millesime.answer.answerer import MAX_TOKENS
from millesime.answer.context import passages
from millesime.answer.rendering import render
from millesime.answer.verifier import verify
from millesime.config import Settings
from millesime.data.corpus import QUESTIONS_PATH, FiscalQuestion, load_questions
from millesime.dates import resolve
from millesime.dates.model import DATE_PROMPT_VERSION
from millesime.evals.aggregate import MetricsReport, Rate, aggregate
from millesime.evals.cases import (
    CaseScore,
    ClaimJudgement,
    Period,
    VersionFacts,
    claims_to_judge,
    score_case,
)
from millesime.evals.fiscalqa import (
    FiscalResponse,
    Nugget,
    Recall,
    ScoreReport,
    load_nuggets,
    retrieved_recall,
    score_fiscalqa,
)
from millesime.evals.judge import JUDGE_MODEL, JUDGE_PROMPT_VERSION, SYSTEM, Verdict, judge
from millesime.evals.runs import RunManifest, load_split, split_path, write_run
from millesime.evals.subset import first_cases
from millesime.index.spec import SPECS, EmbedderSpec
from millesime.llm import (
    LLM,
    LLMRequest,
    RecordStore,
    SpendLedger,
    cost_nanousd,
    worst_case_input_tokens,
)
from millesime.retrieval.candidates import MissingVectors, require_vectors
from millesime.retrieval.hits import Retriever
from millesime.schema import BenchCase, GoldQuestion
from millesime.store.query import ArticleVersion, Store

SYSTEMS = ("single_pass", "agent", "closed_book", *EXPLORATORY)
_SPLITS = ("dev", "calibration", "test", "fiscalqa", "challenge_dev", "challenge_eval")
# The splits that a listed configuration runs once, whole.
_RUN_ONCE = ("test", "challenge_eval")
_WITHOUT_EMBEDDER = ("regex-lookup", "bm25")
_SAMPLED = 5


class Timelines(Articles, Protocol):
    """What scoring needs on top of what the systems read."""

    def timeline(self, cid: str) -> list[ArticleVersion]: ...


@dataclass(frozen=True)
class BenchResult:
    metrics: MetricsReport | None
    """None for a sample that is not judged."""
    items: list[dict[str, JsonValue]]
    costs: list[int]
    latencies_ms: list[int]
    judge_cost_nanousd: int
    unreadable_verdicts: int


@dataclass(frozen=True)
class FiscalResult:
    score: ScoreReport
    recall: Recall
    actions: dict[str, int]
    items: list[dict[str, JsonValue]]
    costs: list[int]
    latencies_ms: list[int]


class Projection(BaseModel, frozen=True):
    """`expected` rests on assumed call counts and reply sizes, `bound` on the limits."""

    cases: int
    expected_nanousd: int
    bound_nanousd: int


def score_bench(
    system: System,
    cases: Sequence[BenchCase],
    store: Timelines,
    llm: LLM,
    *,
    sample: int = 0,
    workers: int = 8,
    closed: bool = False,
) -> BenchResult:
    """`closed` keeps the question text out of the items. Only sample 0 is judged and scored."""
    judged = _judged(sample)
    questions = [question for case in cases for question in case.questions]
    outcomes = dict(
        zip(
            [q.question_id for q in questions],
            _run_all(system, [q.prompt for q in questions], sample=sample, workers=workers),
            strict=True,
        )
    )
    if closed:
        texts = {q.question_id: q.prompt for q in questions}
        outcomes = {i: redact(_checked(o, texts[i], store)) for i, o in outcomes.items()}
    facts = version_facts(
        store,
        [p.version_id for q in questions for p in q.propositions]
        + [
            claim.version_id
            for outcome in outcomes.values()
            if outcome.answer
            for claim in outcome.answer.claims
        ],
    )
    pending = [
        item
        for question in (questions if judged else [])
        if (answer := outcomes[question.question_id].answer)
        for item in claims_to_judge(answer, question, facts)
    ]
    verdicts = judge(pending, llm)
    judgements: dict[str, list[ClaimJudgement]] = {}
    for verdict in verdicts:
        judgements.setdefault(verdict.question_id, []).append(verdict.judgement)

    scores: list[CaseScore] = []
    items: list[dict[str, JsonValue]] = []
    costs: list[int] = []
    latencies: list[int] = []
    for case in cases:
        ids = [q.question_id for q in case.questions]
        costs.append(sum(outcomes[i].cost_nanousd for i in ids))
        latencies.append(sum(outcomes[i].latency_ms for i in ids))
        items.append(
            {
                "case_id": case.case_id,
                "category": case.category,
                "cost_nanousd": costs[-1],
                "latency_ms": latencies[-1],
                "outcomes": {i: outcomes[i].model_dump(mode="json") for i in ids},
            }
        )
        if judged:
            score = score_case({i: outcomes[i].answer for i in ids}, case, facts, judgements)
            scores.append(score)
            items[-1] |= {
                "score": score.model_dump(mode="json"),
                "verdicts": [_dump(v) for v in verdicts if v.question_id in ids],
            }
    return BenchResult(
        metrics=aggregate(scores, cases) if judged else None,
        items=items,
        costs=costs,
        latencies_ms=latencies,
        judge_cost_nanousd=sum(v.cost_nanousd for v in verdicts),
        unreadable_verdicts=sum(not v.readable for v in verdicts),
    )


def _judged(sample: int) -> bool:
    """Nobody reads the score of a second sample, and the judge costs far more than the answers."""
    return sample == 0


def outcome_lines(result: BenchResult, *, sample: int, closed: bool) -> str:
    """What the console says of the answers and of the judge."""
    if result.metrics is None:
        return f"{_counts(result.items)}\nsample {sample} is not judged: no score"
    return (
        f"{_counts(result.items) if closed else _table(result.metrics)}\n"
        f"judge: {result.judge_cost_nanousd / 1e9:.4f} USD, "
        f"{result.unreadable_verdicts} unreadable verdict(s)"
    )


def _checked(outcome: Outcome, question: str, store: Timelines) -> Outcome:
    """The verifier reads the question, which a closed split does not keep: run it now.

    `millesime.abstain.features.checked` leaves an outcome with a verify step as it is.
    """
    answer = outcome.answer
    if answer is None or answer.action != "answer":
        return outcome
    if any(step.node == "verify" for step in outcome.steps):
        return outcome
    violations = tuple(verify(answer, outcome.as_of, store, question=question))
    step = Step(
        node="verify",
        summary=f"{len(violations)} violation(s), checked for the record",
        detail={"violations": [v.model_dump(mode="json") for v in violations]},
        cost_nanousd=0,
        latency_ms=0,
    )
    return outcome.model_copy(update={"violations": violations, "steps": (*outcome.steps, step)})


def score_questions(
    system: System,
    questions: Sequence[FiscalQuestion],
    store: Timelines,
    nuggets: Mapping[str, Sequence[Nugget]],
    *,
    sample: int = 0,
    workers: int = 8,
) -> FiscalResult:
    """FiscalQA original: its rubric reads the answer as the user would see it."""
    outcomes = _run_all(system, [q.prompt for q in questions], sample=sample, workers=workers)
    responses = [
        FiscalResponse(
            qid=question.qid,
            model=system.name,
            condition=system.name,
            response_text=_shown(outcome, store),
            gold_version_id=question.version_id,
            # A passage of two dates has two hits.
            retrieved_version_ids=tuple(dict.fromkeys(hit.version_id for hit in outcome.hits)),
        )
        for question, outcome in zip(questions, outcomes, strict=True)
    ]
    actions: dict[str, int] = {}
    for outcome in outcomes:
        action = outcome.answer.action if outcome.answer else "none"
        actions[action] = actions.get(action, 0) + 1
    recall = retrieved_recall(responses, k=PASSAGES)[system.name, system.name]
    return FiscalResult(
        score=score_fiscalqa(responses, nuggets=nuggets),
        recall=recall,
        actions=actions,
        items=[
            {
                "qid": question.qid,
                "response_text": response.response_text,
                "outcome": outcome.model_dump(mode="json"),
            }
            for question, response, outcome in zip(questions, responses, outcomes, strict=True)
        ],
        costs=[o.cost_nanousd for o in outcomes],
        latencies_ms=[o.latency_ms for o in outcomes],
    )


def projection(
    system: str,
    cases: Sequence[BenchCase],
    retriever: Retriever | None,
    store: Timelines,
    *,
    model: str = MODEL,
    today: date | None = None,
    limit: int = PASSAGES,
    sample: int = 0,
) -> Projection:
    """From the prompts of the first cases, without a model: dates the parser cannot read are
    taken from gold."""
    today = today or Settings.load().today
    sampled = cases[:_SAMPLED]
    expected = bound = 0
    for case in sampled:
        for question in case.questions:
            as_of = resolve(question.prompt, today, None)
            dates = as_of.dates or tuple(p.on for p in question.propositions) or (today,)
            if system in EXPLORATORY:
                dates = (today,)
            shown = []
            if retriever is not None:
                ranked = {on: retriever.search(question.prompt, on, DEPTH) for on in dates}
                shown = passages(ranked, limit, store=store)
            answer = answer_prompt.user_prompt(question.prompt, dates, shown)
            for call in _calls(system, model, question.prompt, answer):
                size = worst_case_input_tokens(call.request)
                bound += call.most * cost_nanousd(model, size, call.request.max_tokens)
                # French runs at about 3.5 bytes a token.
                expected += round(
                    call.usual * cost_nanousd(model, round(size / 3.5), call.reply_tokens)
                )
            # One judge call for each gold amount, half price as a batch.
            for proposition in question.propositions if _judged(sample) else ():
                cited = store.version(proposition.version_id)
                text = SYSTEM + (cited.text if cited else "") + proposition.span * 2
                request = LLMRequest(
                    model=JUDGE_MODEL,
                    system="",
                    prompt=text,
                    max_tokens=4_000,
                    stage="judge",
                )
                size = worst_case_input_tokens(request)
                bound += cost_nanousd(JUDGE_MODEL, size, 4_000, batch=True)
                expected += cost_nanousd(JUDGE_MODEL, round(size / 3.5), 400, batch=True)
    share = len(cases) / len(sampled)
    return Projection(
        cases=len(cases),
        expected_nanousd=round(expected * share),
        bound_nanousd=round(bound * share),
    )


@dataclass(frozen=True)
class _Call:
    request: LLMRequest
    usual: float
    """Times the call is expected to be made, and at most made, for one question."""
    most: int
    reply_tokens: int


def _calls(system: str, model: str, question: str, answer: str) -> list[_Call]:
    def call(system_prompt: str, prompt: str, max_tokens: int) -> LLMRequest:
        return LLMRequest(
            model=model, system=system_prompt, prompt=prompt, max_tokens=max_tokens, stage="dry"
        )

    # One date call for the few questions the parser cannot read.
    dates = _Call(call("", question, 2_000), usual=0.2, most=1, reply_tokens=200)
    if system == CurrentText.name:
        undated = call(answer_prompt.UNDATED_SYSTEM, answer, MAX_TOKENS)
        return [_Call(undated, usual=1, most=2, reply_tokens=600)]
    if system == "closed_book":
        closed = call(closed_book_prompt.SYSTEM, question, MAX_TOKENS)
        return [dates, _Call(closed, usual=1, most=2, reply_tokens=500)]
    drafting = call(answer_prompt.SYSTEM, answer, MAX_TOKENS)
    if system in ("single_pass", CurrentTextTold.name):
        return [dates, _Call(drafting, usual=1, most=2, reply_tokens=600)]
    planning = call(plan_prompt.SYSTEM, question, 3_000)
    judging = call(evidence_prompt.SYSTEM, answer, 3_000)
    return [
        dates,
        _Call(planning, usual=1, most=2, reply_tokens=300),
        _Call(judging, usual=1.5, most=3, reply_tokens=500),
        # A repair is the second draft.
        _Call(drafting, usual=1.2, most=2, reply_tokens=600),
    ]


def _run_all(system: System, prompts: Sequence[str], *, sample: int, workers: int) -> list[Outcome]:
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(system.run, prompt, sample=sample) for prompt in prompts]
        try:
            return [future.result() for future in futures]
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise


def version_facts(store: Timelines, version_ids: Sequence[str]) -> dict[str, VersionFacts]:
    """Versions the store does not know are left out: a claim that cites one is already wrong."""
    facts: dict[str, VersionFacts] = {}
    for version_id in dict.fromkeys(version_ids):
        version = store.version(version_id)
        if version is None:
            continue
        periods = tuple(
            Period(valid_from=v.valid_from, valid_to=v.valid_to)
            for v in store.timeline(version.cid)
            if v.version_id == version_id
        )
        facts[version_id] = VersionFacts(text=version.text, periods=periods)
    return facts


def _shown(outcome: Outcome, store: Timelines) -> str:
    answer = outcome.answer
    if answer is None:
        return ""
    # `render` cannot quote a version the model made up.
    if any(store.version(claim.version_id) is None for claim in answer.claims):
        return "\n".join(f"{c.subject} : {c.value} {c.unit}. « {c.quote} »" for c in answer.claims)
    return render(answer, store)


def _dump(verdict: Verdict) -> JsonValue:
    return verdict.model_dump(mode="json")


def _summary(costs: Sequence[int], latencies_ms: Sequence[int]) -> str:
    cost = np.percentile(np.asarray(costs), [50, 95]) / 1e9
    latency = np.percentile(np.asarray(latencies_ms), [50, 95]) / 1000
    return (
        f"cost per case: median {cost[0]:.5f} USD, p95 {cost[1]:.5f}, total "
        f"{sum(costs) / 1e9:.4f}\nlatency per case: median {latency[0]:.2f} s, p95 {latency[1]:.2f}"
    )


def _rate(rate: Rate) -> str:
    share = "-" if rate.value is None else f"{rate.value:.1%}"
    return f"{share} ({rate.numerator}/{rate.denominator})"


def _table(report: MetricsReport) -> str:
    lines: list[str] = []
    for name, metrics in [("overall", report.overall), *report.by_category.items()]:
        error = metrics.error_share
        lines.append(
            f"{name}: grounded {_rate(metrics.grounded_accuracy)}, "
            f"coverage {_rate(metrics.coverage)}, error share {_rate(error)}, "
            f"refusal {_rate(metrics.refusal_rate)}, ask {_rate(metrics.ask_rate)}"
        )
    return "\n".join(lines)


def _counts(items: Sequence[Mapping[str, JsonValue]]) -> str:
    """For a closed split: how many, without a text and without a rate to tune on."""
    actions: dict[str, int] = {}
    for item in items:
        outcomes = item["outcomes"]
        assert isinstance(outcomes, dict)
        for stored in outcomes.values():
            answer = Outcome.model_validate(stored).answer
            action = answer.action if answer else "none"
            actions[action] = actions.get(action, 0) + 1
    return f"cases: {len(items)}, questions by action: {actions}"


def _git(*arguments: str) -> str:
    command = ["git", *arguments]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()


def _prompts_hash() -> str:
    return hashlib.sha256((prompts_hash() + JUDGE_PROMPT_VERSION).encode()).hexdigest()


def _configured_prompts_hash(system: str) -> str:
    """`current_text_told` says a sentence of its own, which no prompt file holds."""
    if system != CurrentTextTold.name:
        return _prompts_hash()
    return hashlib.sha256((_prompts_hash() + TEXTS_OF).encode()).hexdigest()


def _embedder_key(name: str) -> str:
    """Names the weights: another model saved in the same folder is another configuration."""
    return (SPECS.get(name) or EmbedderSpec(name=name, revision=None)).key


def configuration(arguments: argparse.Namespace, *, root: Path = Path(".")) -> Configuration:
    """What makes a confirmatory arm. A setting the system ignores is left empty."""
    searches = arguments.system != "closed_book"
    embeds = searches and arguments.retriever not in _WITHOUT_EMBEDDER
    return Configuration(
        system=arguments.system,
        model=arguments.model,
        retriever=arguments.retriever if searches else None,
        embedder=_embedder_key(arguments.embedder) if embeds else None,
        passages=arguments.passages if searches else None,
        cost_limit_usd=arguments.cost_limit if arguments.system == "agent" else None,
        sample=arguments.sample,
        prompts_hash=_configured_prompts_hash(arguments.system),
        date_prompt_hash=DATE_PROMPT_VERSION,
        depth=DEPTH if searches else None,
        max_calls=MAX_CALLS if arguments.system == "agent" else None,
        gate=listed_gate(arguments.system, root=root),
        first_cases=arguments.first_cases,
        exploratory=arguments.system in EXPLORATORY,
    )


def source_of(split: str) -> Path:
    """The file of a split, for the data digest of the manifest."""
    return split_path(Path("."), split)


def load_cases(arguments: argparse.Namespace, *, root: Path = Path(".")) -> list[BenchCase]:
    """The cases of a benchmark split; `test` and `challenge_eval` only for a listed
    configuration, run whole."""
    if arguments.split not in _RUN_ONCE:
        return _share(load_split(arguments.split, root=root), arguments)[: arguments.limit]
    _whole(arguments)
    if arguments.split == "challenge_eval":
        # Read before the start is noted: a file that cannot be read leaves no trace.
        cases = load_split(arguments.split, root=root)
        permit_challenge(configuration(arguments, root=root), arguments.reason, root=root)
        return cases
    listed = configuration(arguments, root=root)
    return _share(open_confirmatory(listed, arguments.reason, root=root), arguments)


def _whole(arguments: argparse.Namespace) -> None:
    # A listed test arm may hold the first cases only; the challenge cases are never cut.
    cut = arguments.split == "challenge_eval" and arguments.first_cases is not None
    if arguments.limit is not None or arguments.dry_run or cut:
        first = " or --first-cases" if cut else ""
        raise Refused(
            f"{arguments.split} runs whole and once: no --limit{first}, "
            "and project costs on calibration"
        )


def _share(cases: list[BenchCase], arguments: argparse.Namespace) -> list[BenchCase]:
    if arguments.first_cases is None:
        return cases
    chosen = set(first_cases(cases, arguments.first_cases))
    return [case for case in cases if case.case_id in chosen]


def _write(
    arguments: argparse.Namespace,
    source: Path,
    items: list[dict[str, JsonValue]],
    costs: Sequence[int],
    latencies_ms: Sequence[int],
    judge_cost: int,
    models: tuple[str, ...],
) -> Path:
    now = datetime.now(UTC)
    ran = configuration(arguments)
    p50, p95 = np.percentile(np.asarray(latencies_ms), [50, 95]) / 1000
    arm = arguments.system
    if arguments.system != "closed_book":
        arm += f":{arguments.retriever}"
    manifest = RunManifest(
        run_id=run_id(ran, arguments.split, f"{now:%Y%m%dT%H%M%S}"),
        created_at=now,
        git_commit=_git("rev-parse", "HEAD"),
        git_dirty=bool(_git("status", "--porcelain", "--", "src", "migrations")),
        # Named by the split, as its readers look it up: a challenge file is `dev.jsonl` too.
        dataset_sha256={
            source.name if arguments.split == "fiscalqa" else f"{arguments.split}.jsonl": (
                hashlib.sha256(source.read_bytes()).hexdigest()
            )
        },
        arm=arm,
        model_ids=models,
        prompts_hash=ran.prompts_hash,
        seed=arguments.sample,
        split=arguments.split,
        cost_nano_usd=sum(costs) + judge_cost,
        latency_p50_s=float(p50),
        latency_p95_s=float(p95),
    )
    directory = write_run(manifest, items)
    settings_used = {
        **vars(arguments),
        # Read back by the gate and the report: files and code may have changed by then.
        "configuration": ran.model_dump(mode="json"),
        "depth": DEPTH,
        "max_calls": MAX_CALLS,
        "judge_cost_nanousd": judge_cost,
    }
    if arguments.split != "fiscalqa":
        settings_used["judged"] = _judged(arguments.sample)
    (directory / "config.json").write_text(json.dumps(settings_used, indent=2) + "\n")
    return directory


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", required=True, choices=SYSTEMS)
    parser.add_argument("--split", default="dev", choices=_SPLITS)
    parser.add_argument("--limit", type=int, help="first N cases or questions")
    parser.add_argument(
        "--first-cases",
        type=int,
        help="of a benchmark split, the first N in rank order spread over the categories",
    )
    parser.add_argument("--dry-run", action="store_true", help="project the cost, send nothing")
    parser.add_argument("--retriever", default="hybrid+rerank", help="an arm of `retrieval`")
    parser.add_argument("--embedder", default="BAAI/bge-m3", help="model name or directory")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--passages", type=int, default=PASSAGES)
    parser.add_argument(
        "--cost-limit",
        type=float,
        default=COST_LIMIT_USD,
        help="USD per question, agent only; a dearer model needs more",
    )
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--reason", help="why the test split is read; goes to the access log")
    parser.add_argument(
        "--write-confirmatory",
        action="store_true",
        help=f"add this configuration to {CONFIRMATORY_PATH} and stop",
    )
    return parser.parse_args(argv)


def _retriever(arguments: argparse.Namespace, settings: Settings) -> Retriever:
    """The arm behind the result cache, which also keeps threads from searching at once.

    The models are loaded here, after their vectors are found to be there.
    """
    conn = psycopg.connect(settings.database_url, autocommit=True)
    embeds = arguments.retriever not in _WITHOUT_EMBEDDER
    if embeds:
        require_vectors(conn, _embedder_key(arguments.embedder), arguments.embedder)
    # Imported here: the arms load torch.
    from millesime.index.embed import load_embedder
    from millesime.retrieval.cache import cached

    embedder = None
    if embeds:
        embedder = load_embedder(arguments.embedder)
    return cached(
        arguments.retriever,
        conn,
        path=settings.local_dir / "retrieval_cache.sqlite",
        embedder=embedder,
        today=settings.today,
        local_dir=settings.local_dir,
    )


def _llm(settings: Settings) -> LLM:
    return LLM(
        mode="live",
        ledger=SpendLedger(settings.local_dir / "spend.sqlite"),
        records=RecordStore(settings.local_dir / "records.sqlite", settings.recordings_dir),
    )


def _dry_cases(questions: Sequence[FiscalQuestion]) -> list[BenchCase]:
    """FiscalQA questions in the shape `projection` reads; it has a judge only on dev."""
    return [
        BenchCase(
            case_id=q.qid,
            category="dateless",
            cid=None,
            questions=(
                GoldQuestion(question_id=q.qid, prompt=q.prompt, action="ask", propositions=()),
            ),
            notes={},
        )
        for q in questions
    ]


def main() -> None:
    arguments = parse_arguments()
    if arguments.write_confirmatory:
        added = write_confirmatory(configuration(arguments))
        state = "added to" if added else "already in"
        print(f"{configuration(arguments).model_dump_json()} {state} {CONFIRMATORY_PATH}")
        return
    settings = Settings.load()
    closed = arguments.split == "test"
    if arguments.split == "fiscalqa" and arguments.first_cases is not None:
        raise SystemExit("--first-cases is for a benchmark split")
    # Everything that can fail comes before the cases: reading the test split notes its one start.
    try:
        if arguments.split in _RUN_ONCE:
            _whole(arguments)
        store = Store(psycopg.connect(settings.database_url, autocommit=True))
        retriever = None if arguments.system == "closed_book" else _retriever(arguments, settings)
        llm = None if arguments.dry_run else _llm(settings)
        if arguments.split != "fiscalqa":
            source = source_of(arguments.split)
            cases = load_cases(arguments)
            questions: list[FiscalQuestion] = []
        else:
            source = settings.data_dir / QUESTIONS_PATH
            questions = load_questions(settings.data_dir)[: arguments.limit]
            cases = _dry_cases(questions)
    except (Refused, MissingVectors) as refusal:
        raise SystemExit(f"refused: {refusal}") from None

    if arguments.dry_run:
        projected = projection(
            arguments.system,
            cases,
            retriever,
            store,
            model=arguments.model,
            limit=arguments.passages,
            sample=arguments.sample,
        )
        print(
            f"{arguments.system} on {projected.cases} cases of {arguments.split}: about "
            f"{projected.expected_nanousd / 1e9:.3f} USD, at most "
            f"{projected.bound_nanousd / 1e9:.3f} USD (retries of the client excluded)"
        )
        return

    assert llm is not None
    system = _system(arguments, retriever, store, llm)
    models = (arguments.model,)
    if retriever is not None:
        models += (arguments.embedder,)
    if arguments.split != "fiscalqa":
        result = score_bench(
            system,
            cases,
            store,
            llm,
            sample=arguments.sample,
            workers=arguments.workers,
            closed=closed,
        )
        directory = _write(
            arguments,
            source,
            result.items,
            result.costs,
            result.latencies_ms,
            result.judge_cost_nanousd,
            (*models, JUDGE_MODEL) if _judged(arguments.sample) else models,
        )
        print(outcome_lines(result, sample=arguments.sample, closed=closed))
        print(_summary(result.costs, result.latencies_ms))
    else:
        fiscal = score_questions(
            system,
            questions,
            store,
            load_nuggets(settings.data_dir),
            sample=arguments.sample,
            workers=arguments.workers,
        )
        directory = _write(
            arguments, source, fiscal.items, fiscal.costs, fiscal.latencies_ms, 0, models
        )
        pooled = fiscal.score.pooled(system.name)
        print(f"FiscalQA: strict {pooled.strict:.1%}, coverage {pooled.coverage:.1%}, n={pooled.n}")
        print(f"gold version among the passages: {fiscal.recall.hits}/{fiscal.recall.n}")
        print(f"actions: {fiscal.actions}")
        print(_summary(fiscal.costs, fiscal.latencies_ms))
    print(f"run record: {directory}")


def _system(
    arguments: argparse.Namespace, retriever: Retriever | None, store: Store, llm: LLM
) -> System:
    model: str = arguments.model
    limit: int = arguments.passages
    if retriever is None:
        return closed_book(store, llm, model=model)
    if arguments.system == "agent":
        cost_limit: float = arguments.cost_limit
        return agent(retriever, store, llm, model=model, passages=limit, cost_limit_usd=cost_limit)
    if arguments.system in EXPLORATORY:
        today = Settings.load().today
        kind = CurrentText if arguments.system == CurrentText.name else CurrentTextTold
        return kind(retriever, store, llm, today=today, model=model, limit=limit)
    return single_pass(retriever, store, llm, model=model, passages=limit)


if __name__ == "__main__":
    main()
