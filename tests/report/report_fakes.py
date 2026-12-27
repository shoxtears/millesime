"""A small repository on disk whose run records come from the real writers."""

import hashlib
import json
import subprocess
from datetime import date
from pathlib import Path

from agent_fakes import Articles, FakeRetriever, Scripted, answer, scripted_llm

from millesime.abstain.fit import run_fit
from millesime.abstain.gate import fit, save_gate, stamp
from millesime.agent import evaluate, single_pass
from millesime.agent.confirmatory import write_confirmatory
from millesime.evals.aggregate import RankedVersion
from millesime.evals.confirmatory import RetrievalConfiguration, add_listed
from millesime.index.spec import SPECS
from millesime.quantities import Unit
from millesime.retrieval import evaluate as retrieval
from millesime.schema import BenchCase, GoldProposition, GoldQuestion

CASES = 6
BASE = SPECS["BAAI/bge-m3"].key
TUNED = "tuned@2"
RERANKER = "reranker@3"
README = """# T

Typed text.

<!-- report:verdicts -->
<!-- /report -->

<!-- report:retrieval -->
<!-- /report -->

<!-- report:h1 -->
<!-- /report -->

<!-- report:h5 -->
<!-- /report -->

<!-- report:negative -->
<!-- /report -->

<!-- report:checks -->
<!-- /report -->

<!-- report:injection -->
<!-- /report -->

<!-- report:h2 -->
<!-- /report -->

<!-- report:judge -->
<!-- /report -->

<!-- report:figure-ladder -->
<!-- /report -->

Readings: <!-- report:test-readings --><!-- /report -->.
"""


def case_id(split: str, number: int) -> str:
    return f"{split}-implicit_date-{number:04d}"


def case(case_id: str) -> BenchCase:
    version = Articles().version("OLD900")
    assert version is not None
    proposition = GoldProposition(
        on=date(2012, 3, 1),
        cid="CID-900",
        version_id="OLD900",
        subject="taux",
        condition="",
        value="12",
        unit=Unit.PERCENT,
        span=version.text,
        span_start=0,
        span_end=len(version.text),
    )
    question = GoldQuestion(
        question_id=f"{case_id}-q",
        prompt=f"Quel était le taux au 1er mars 2012 (dossier {case_id}) ?",
        action="answer",
        propositions=(proposition,),
    )
    return BenchCase(
        case_id=case_id,
        category="implicit_date",
        cid=f"CID-{case_id}",
        questions=(question,),
        notes={"change_kind": "amount", "wording": "1", "template": question.prompt},
    )


def project(root: Path) -> None:
    """Protocol manifest, dev, calibration and test cases, README and an empty role file."""
    for command in (["init", "-q"], ["commit", "-q", "--allow-empty", "-m", "start"]):
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.test"]
        subprocess.run(["git", "-C", str(root), *identity, *command], check=True)
    quotas = dict.fromkeys(
        (
            "explicit_twin",
            "implicit_date",
            "comparison",
            "refusal",
            "outside_corpus",
            "dateless",
        ),
        CASES,
    )
    _put(
        root / "data/splits/manifest.json",
        {
            "protocol_commit": "0123456789",
            "quotas": dict.fromkeys(("dev", "calibration", "test"), quotas),
        },
    )
    for split in ("dev", "calibration", "test"):
        cases = [case(case_id(split, i)) for i in range(CASES)]
        path = root / "data/bench" / f"{split}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(c.model_dump_json() + "\n" for c in cases))
    masked = root / "data/bench/fiscalqa_masked.jsonl"
    masked.write_text("{}\n")
    questions = root / "data/raw/data/benchmark/questions.json"
    _put(questions, [])
    splits = root / "data/splits/manifest.json"
    content = json.loads(splits.read_bytes())
    digest = hashlib.sha256(questions.read_bytes()).hexdigest()
    content["dataset_sha256"] = {"data/benchmark/questions.json": digest}
    _put(splits, content)
    (root / "README.md").write_text(README)
    roles(root)


def roles(root: Path, **content: object) -> None:
    _put(root / "reports/confirmatory.json", content)


def choices(root: Path, **changes: object) -> None:
    content = {
        "base_embedder": BASE,
        "tuned_embedder": TUNED,
        "tuned_from": BASE,
        "h3_k": 5,
        "shipped_arm": "hybrid+rerank",
    }
    _put(root / "reports/choices.json", content | changes)


def commit(root: Path) -> None:
    """The list of permitted configurations counts once it is committed."""
    if not (root / "data/confirmatory.json").is_file():
        return
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.test"]
    for command in (
        ["add", "data/confirmatory.json"],
        ["commit", "-q", "-m", "permit", "--allow-empty"],
    ):
        subprocess.run(["git", "-C", str(root), *identity, *command], check=True)


def bench_run(
    root: Path,
    system: str,
    split: str,
    *,
    right: int,
    sample: int = 0,
    count: int = CASES,
    extra: tuple[str, ...] = (),
) -> str:
    """A run that is right on the first `right` cases and cites the wrong version on the rest.

    Both roles are played by the single pass: the record does not differ in shape.
    """
    cases = [case(case_id(split, i)) for i in range(count)]
    good = answer(("P1", "2012-03-01", "OLD900"))
    bad = answer(("P2", "2012-03-01", "OTHER"))
    bad["claims"][0].update(value="40", unit="€")  # type: ignore[index]
    verdict = {"condition": "consistent", "supported": True, "reason": "ok"}
    replies: list[object] = [*[good] * right, *[bad] * (count - right)]
    store = Articles()
    scratch = root / ".local" / f"{system}-{split}-{sample}-{len(extra)}-{count}"
    scratch.mkdir(parents=True)
    judged: list[object] = [verdict] * count
    llm = scripted_llm(Scripted({"answer": replies, "judge": judged}), scratch)
    one = single_pass(FakeRetriever(store), store, llm)
    closed = split == "test"
    result = evaluate.score_bench(one, cases, store, llm, sample=sample, workers=1, closed=closed)
    arguments = evaluate.parse_arguments(
        ["--system", system, "--split", split, "--sample", str(sample), *extra]
    )
    directory = evaluate._write(
        arguments,
        root / "data/bench" / f"{split}.jsonl",
        result.items,
        result.costs,
        result.latencies_ms,
        result.judge_cost_nanousd,
        (arguments.model, arguments.embedder),
    )
    if closed:
        write_confirmatory(evaluate.configuration(arguments), root=root)
        return directory.name
    return _renamed(root, directory.name, f"{directory.name}-{sample}")


def _renamed(root: Path, old: str, new: str) -> str:
    """Ids carry the second only, and two samples are written within one here."""
    directory = (root / "runs" / old).rename(root / "runs" / new)
    manifest = directory / "manifest.json"
    manifest.write_text(manifest.read_text().replace(old, new))
    return new


def retrieval_run(
    root: Path,
    split: str,
    arm: str,
    found: int | set[int],
    model: str | None = BASE,
    *,
    per_article: int = 1,
    permit: bool = True,
) -> str:
    """Six articles; the gold one is first for the first `found` questions, or for those."""
    found = set(range(found)) if isinstance(found, int) else found
    queries = [
        retrieval.Query(
            f"q{i}",
            "question",
            date(2012, 3, 1),
            f"A{i // per_article}",
            f"V{i // per_article}",
            "implicit_date",
        )
        for i in range(CASES * per_article)
    ]
    rankings = {
        (q.question_id, q.on): [
            RankedVersion(cid=q.cid, version_id=q.version_id)
            if i in found
            else RankedVersion(cid="other", version_id="other")
        ]
        for i, q in enumerate(queries)
    }
    source = (
        root / "data/raw/data/benchmark/questions.json"
        if split == "fiscalqa_original"
        else root / f"data/bench/{split}.jsonl"
    )
    if arm in ("regex-lookup", "bm25"):
        model = None
    reranker = RERANKER if "rerank" in arm else None
    configuration = RetrievalConfiguration(arm=arm, embedder=model, reranker=reranker)
    if permit and split in ("test", "fiscalqa_masked"):
        add_listed("retrieval", configuration, root=root)
    run = retrieval._record(
        retrieval._Dataset(split, queries, source),
        arm,
        tuple(m for m in (model, reranker) if m),
        "",
        rankings,
        {"p50": 0.1, "p95": 0.2},
        configuration=configuration,
        state=retrieval.RepositoryState(commit="0" * 40, dirty=False),
    )
    if split in ("test", "fiscalqa_masked"):
        return run
    return _renamed(root, run, f"{run}-{len(list((root / 'runs').iterdir()))}")


def gate(root: Path, system: str) -> str:
    """A gate that shows every answer the verifier accepts."""
    fitted = fit([(_any_features(), False, "a")], system=system)
    path = root / "reports" / f"gate_{system}.json"
    save_gate(stamp(fitted.model_copy(update={"threshold": 0.0})), path)
    return f"reports/gate_{system}.json"


def calibrate(root: Path, system: str, dev: list[str], calibration: list[str]) -> None:
    run_fit(
        system,
        [root / "runs" / r for r in dev],
        [root / "runs" / r for r in calibration],
        store=Articles(),
        dev_cases=[case(case_id("dev", i)) for i in range(CASES)],
        questions=[],
        nuggets={},
        root=root,
    )


def _any_features():
    from millesime.abstain.features import Features

    return Features(
        top_score=0.5, margin=0.1, violations=0, repaired=False, date_confidence=1, agreement=1
    )


def _put(path: Path, content: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content))
