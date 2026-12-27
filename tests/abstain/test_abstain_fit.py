"""The command on run records written by hand, and the gate applied to them."""

import json
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

import pytest
from abstain_fakes import ON, QUOTE, answered, claim, hit, outcome
from pydantic import JsonValue

from millesime.abstain.fit import run_fit
from millesime.abstain.gate import load_gate, stamp
from millesime.abstain.stored import apply_gate, bench_rows, fiscal_error, pairs
from millesime.agent import evaluate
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


def bench_run(root: Path, split: str, sample: int, spec, **changes) -> Path:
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
    return write(root, split, sample, items, **changes)


def write(
    root: Path,
    split: str,
    sample: int,
    items,
    *,
    settings: Sequence[str] = (),
    record: Mapping[str, JsonValue] | None = None,
    **manifest: object,
) -> Path:
    """A run as `millesime.agent.evaluate` leaves it: manifest, items and `config.json`."""
    arguments = evaluate.parse_arguments(
        ["--system", "single_pass", "--split", split, "--sample", str(sample), *settings]
    )
    fields = {
        "run_id": f"{split}-{sample}",
        "created_at": datetime.now(UTC),
        "git_commit": "c",
        "git_dirty": False,
        "dataset_sha256": {split: "d"},
        "arm": "single_pass:hybrid+rerank",
        "model_ids": ("m",),
        "prompts_hash": "p",
        "seed": sample,
        "split": split,
        "cost_nano_usd": 0,
        "latency_p50_s": 0,
        "latency_p95_s": 0,
    }
    directory = write_run(RunManifest.model_validate(fields | manifest), items, root=root)
    recorded = evaluate.configuration(arguments).model_copy(
        update={
            "prompts_hash": (fields | manifest)["prompts_hash"],
            "depth": (record or {}).get("depth", 20),
        }
    )
    used = {
        **vars(arguments),
        "depth": 20,
        "max_calls": 8,
        "configuration": recorded.model_dump(mode="json"),
        **(record or {}),
    }
    (directory / "config.json").write_text(json.dumps(used))
    return directory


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


def fitted(tmp_path: Path, *, calibrated: Sequence[str] = (), commit: str = "c"):
    dev = [bench_run(tmp_path, "dev", sample, spec("d")) for sample in (0, 1)]
    fiscal = [fiscal_run(tmp_path, sample) for sample in (0, 1)]
    calibration = [
        bench_run(tmp_path, "calibration", s, spec("k"), settings=calibrated, git_commit=commit)
        for s in (0, 1)
    ]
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


def two(tmp_path, split, **second):
    """The pair of `split`, its second sample written with `second`."""
    return [
        bench_run(tmp_path, split, 0, spec("d")),
        bench_run(tmp_path, split, 1, spec("d"), **second),
    ]


@pytest.mark.parametrize(
    ("second", "complaint"),
    [
        ({"dataset_sha256": {"dev": "other"}}, "data"),
        ({"settings": ("--passages", "4")}, "settings"),
        ({"settings": ("--embedder", "Qwen/Qwen3-Embedding-0.6B")}, "settings"),
        ({"prompts_hash": "other"}, "settings"),
        ({"record": {"depth": 5}}, "settings"),
        ({"record": {"limit": 3}}, "limit"),
        ({"record": {"first_cases": 10}}, "limit"),
        ({"git_dirty": True}, "uncommitted"),
    ],
)
def test_two_samples_that_did_not_run_the_same_whole_thing_are_refused(tmp_path, second, complaint):
    with pytest.raises(ValueError, match=complaint):
        pairs(two(tmp_path, "dev", **second), "single_pass")


def test_dev_samples_may_come_from_two_commits_and_calibration_ones_may_not(tmp_path):
    assert pairs(two(tmp_path / "a", "dev", git_commit="e"), "single_pass")

    with pytest.raises(ValueError, match="commit"):
        pairs(two(tmp_path / "b", "calibration", git_commit="e"), "single_pass")


def test_a_run_without_its_recorded_configuration_is_refused(tmp_path):
    runs = two(tmp_path, "dev")
    path = runs[0] / "config.json"
    content = json.loads(path.read_text())
    del content["configuration"]
    path.write_text(json.dumps(content))

    with pytest.raises(ValueError, match="configuration"):
        pairs(runs, "single_pass")


def test_a_configuration_that_the_run_recorded_is_the_one_read(tmp_path):
    runs = two(tmp_path, "dev")
    (pair,) = pairs(runs, "single_pass").values()
    recorded = pair.first.configuration.model_copy(update={"date_prompt_hash": "then"})
    path = runs[0] / "config.json"
    content = json.loads(path.read_text()) | {"configuration": recorded.model_dump(mode="json")}
    path.write_text(json.dumps(content))

    with pytest.raises(ValueError, match="settings"):
        pairs(runs, "single_pass")


def test_calibration_runs_set_up_otherwise_than_the_fitting_runs_are_refused(tmp_path):
    with pytest.raises(ValueError, match="settings"):
        fitted(tmp_path, calibrated=("--passages", "4"))


def test_the_gate_keeps_the_configuration_of_its_calibration_and_its_version_covers_it(tmp_path):
    fitted(tmp_path)
    gate = load_gate(tmp_path / "reports" / "gate_single_pass.json")
    assert gate.configuration is not None
    other = gate.configuration.model_copy(update={"passages": 4})

    assert (gate.configuration.passages, gate.configuration.sample) == (8, 0)
    assert stamp(gate).version == gate.version
    assert stamp(gate.model_copy(update={"configuration": other})).version != gate.version


def test_the_gate_is_not_applied_to_a_run_of_another_configuration(tmp_path):
    fitted(tmp_path)
    gate = load_gate(tmp_path / "reports" / "gate_single_pass.json")
    runs = [
        bench_run(tmp_path / "t", "test", s, spec("t"), settings=("--passages", "4"))
        for s in (0, 1)
    ]

    with pytest.raises(ValueError, match="calibrated"):
        apply_gate(gate, *runs, store=Store())


def unjudged(tmp_path, sample):
    given = outcome(answered(), hits=(hit("CID", 0.9, "OLD900"),))
    items = [
        {
            "case_id": "d0",
            "category": "dateless",
            "outcomes": {"d0-q": given.model_dump(mode="json")},
        }
    ]
    return write(tmp_path, "dev", sample, items, record={"judged": False})


def test_the_second_sample_may_be_unjudged_and_the_shown_one_may_not(tmp_path):
    judged = [("d0", "dateless", 0.9, False, "12")]
    second = [bench_run(tmp_path / "a", "dev", 0, judged), unjudged(tmp_path / "a", 1)]
    (pair,) = pairs(second, "single_pass").values()
    assert len(bench_rows(pair, Store(), {"d0": "d0"})) == 1

    shown = [unjudged(tmp_path / "b", 0), bench_run(tmp_path / "b", "dev", 1, judged)]
    with pytest.raises(ValueError, match="not judged"):
        pairs(shown, "single_pass")


def test_runs_of_different_code_are_not_fitted_together_and_the_gate_names_its_commit(tmp_path):
    with pytest.raises(ValueError, match=r"calibration-0.*e|e.*calibration-0"):
        fitted(tmp_path / "mixed", commit="e")

    fitted(tmp_path / "one")

    assert load_gate(tmp_path / "one/reports/gate_single_pass.json").git_commit == "c"
