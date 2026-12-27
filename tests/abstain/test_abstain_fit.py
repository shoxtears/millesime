"""The command on run records written by hand, and the gate applied to them."""

import json
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

from abstain_fakes import ON, QUOTE, answered, claim, hit, outcome

from millesime.abstain.fit import run_fit
from millesime.abstain.gate import load_gate
from millesime.abstain.stored import apply_gate, fiscal_error
from millesime.data.corpus import FiscalQuestion
from millesime.evals.fiscalqa import Nugget
from millesime.evals.runs import RunManifest, write_run
from millesime.schema import BenchCase, GoldQuestion
from millesime.store.query import ArticleVersion

NUGGETS = {"q": (Nugget(nugget_id="n", kind="numeric_tol", target=12, required=True),)}


class Store:
    def version(self, version_id: str) -> ArticleVersion | None:
        if version_id != "OLD900":
            return None
        return ArticleVersion(
            cid="CID",
            version_id="OLD900",
            code_id="LEGITEXT000006069577",
            num="900",
            version_no=Decimal(1),
            status="VIGUEUR",
            section_path="",
            body_html=f"<p>{QUOTE}</p>",
            body_text=QUOTE,
            nota="",
            valid_from=date(2000, 1, 1),
            valid_to=None,
        )

    def in_force(self, cid: str, on: date) -> ArticleVersion | None:
        return self.version("OLD900")


def score(case_id: str, category: str, shown: bool, error: bool) -> dict[str, object]:
    question = {
        "question_id": f"{case_id}-q",
        "grounded": shown and not error,
        "shown": shown,
        "error": error,
        "reasons": [],
    }
    return {
        "case_id": case_id,
        "category": category,
        "grounded": shown and not error,
        "shown": shown,
        "error": error,
        "questions": [question],
    }


def bench_run(root: Path, split: str, sample: int, spec) -> Path:
    """`spec` rows: case id, category, reranker score, is an error, value answered."""
    items = []
    for case_id, category, top, error, value in spec:
        given = outcome(answered(claim(value)), hits=(hit("CID", top, "OLD900"),))
        items.append(
            {
                "case_id": case_id,
                "category": category,
                "outcomes": {f"{case_id}-q": given.model_dump(mode="json")},
                "score": score(case_id, category, True, error),
            }
        )
    return write(root, split, sample, items)


def write(root: Path, split: str, sample: int, items, arm: str = "single_pass:hybrid") -> Path:
    manifest = RunManifest(
        run_id=f"{split}-{sample}",
        created_at=datetime.now(UTC),
        git_commit="c",
        git_dirty=False,
        dataset_sha256={},
        arm=arm,
        model_ids=("m",),
        prompts_hash="p",
        seed=sample,
        split=split,
        cost_nano_usd=0,
        latency_p50_s=0,
        latency_p95_s=0,
    )
    return write_run(manifest, items, root=root)


def dev_case(case_id: str) -> BenchCase:
    question = GoldQuestion(question_id=f"{case_id}-q", prompt="p", action="ask", propositions=())
    return BenchCase(
        case_id=case_id, category="dateless", cid=f"CID-{case_id}", questions=(question,), notes={}
    )


def fiscal_run(root: Path, sample: int) -> Path:
    given = outcome(answered(), hits=(hit("CID", 0.9, "OLD900"),))
    items = [
        {
            "qid": "q",
            "response_text": "Le taux est de 15 %.",
            "outcome": given.model_dump(mode="json"),
        }
    ]
    return write(root, "fiscalqa", sample, items)


def spec(prefix: str):
    # Wrong answers have low reranker scores and are not repeated by the second sample.
    return [
        (f"{prefix}{i}", "implicit_date", 0.2 if i < 3 else 0.9, i < 3, "12") for i in range(20)
    ]


def fitted(tmp_path: Path):
    dev = [bench_run(tmp_path, "dev", sample, spec("d")) for sample in (0, 1)]
    fiscal = [fiscal_run(tmp_path, sample) for sample in (0, 1)]
    calibration = [bench_run(tmp_path, "calibration", s, spec("k")) for s in (0, 1)]
    question = FiscalQuestion(
        qid="q",
        prompt="p",
        date_anchor=ON,
        code="CGI",
        article_cid="CID-F",
        version_id="OLD900",
        canonical_answer="12 %",
    )
    run_fit(
        "single_pass",
        [*dev, *fiscal],
        calibration,
        store=Store(),
        dev_cases=[dev_case(f"d{i}") for i in range(20)],
        questions=[question],
        nuggets=NUGGETS,
        root=tmp_path,
    )
    return calibration


def test_the_command_writes_the_gate_the_curve_and_the_report(tmp_path):
    fitted(tmp_path)

    gate = load_gate(tmp_path / "reports" / "gate_single_pass.json")
    curve = json.loads((tmp_path / "reports" / "risk_coverage_single_pass.json").read_text())
    report = json.loads((tmp_path / "reports" / "abstention_dev.json").read_text())["single_pass"]

    assert gate.system == "single_pass"
    assert curve["gate_version"] == gate.version
    assert curve["points"][-1]["shown"] == 20
    assert set(report["fits"]) == {"dev+fiscalqa", "dev"}
    for fit in report["fits"].values():
        assert fit["dev_loao_log_loss"]["model"] < fit["dev_loao_log_loss"]["constant"]
    # The fiscal answer says 15 where the rubric wants 12.
    assert report["rows"]["fiscalqa"] == {"rows": 1, "errors": 1, "with_violation": 0}


def test_the_stored_run_is_gated_without_a_model(tmp_path):
    calibration = fitted(tmp_path)
    gate = load_gate(tmp_path / "reports" / "gate_single_pass.json")

    applied = apply_gate(gate, *calibration, store=Store())

    assert applied.answers["k0-q"] is not None
    assert applied.answers["k0-q"].action == "refuse"
    assert applied.answers["k5-q"] == answered()
    by_case = {case.case_id: case for case in applied.cases}
    assert (by_case["k0"].shown, by_case["k0"].error) == (False, False)
    assert (by_case["k5"].shown, by_case["k5"].grounded) == (True, True)


def test_a_fiscal_answer_is_an_error_when_a_required_nugget_is_absent():
    assert fiscal_error("q", "Le taux est de 15 %.", NUGGETS)
    assert not fiscal_error("q", "Le taux est de 12 %.", NUGGETS)
    assert not fiscal_error("q", "", NUGGETS)
