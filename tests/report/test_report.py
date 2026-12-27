import json

import pytest
from agent_fakes import Articles
from report_fakes import (
    bench_run,
    calibrate,
    gate,
    project,
    retrieval_run,
    roles,
)

from millesime.report.blocks import fill, hand_typed
from millesime.report.build import build, check, eval_gate
from millesime.report.gold import extract_test_gold
from millesime.report.roles import RoleError


@pytest.fixture
def root(tmp_path, monkeypatch):
    project(tmp_path)
    # The writers of the run records work in the current directory.
    monkeypatch.chdir(tmp_path)
    return tmp_path


def make(root):
    build(root, corpus=Articles(), data_dir=root / "data/raw")
    return json.loads((root / "reports/results.json").read_text())


def differences(root):
    return check(root, corpus=Articles(), data_dir=root / "data/raw")


def gate_problems(root):
    return eval_gate(root, corpus=Articles(), data_dir=root / "data/raw")[0]


def full(root):
    """Every confirmatory role: the agent right everywhere, the single pass on one case."""
    systems = {
        split: {
            system: [
                bench_run(root, system, split, right=right, sample=sample) for sample in (0, 1)
            ]
            for system, right in (("single_pass", 1), ("agent", 6))
        }
        for split in ("dev", "calibration", "test")
    }
    sets = {
        "dev": {"dense": retrieval_run(root, "dev", "dense", 3)},
        "test": {
            "dense": retrieval_run(root, "test", "dense", 1),
            "dense+tuned": retrieval_run(root, "test", "dense", 6, model="tuned"),
        },
    }
    gates = {system: gate(root, system) for system in ("single_pass", "agent")}
    for system in gates:
        calibrate(root, system, systems["dev"][system], systems["calibration"][system])
        # run_fit wrote its own gate over the one above; it is the one that counts.
    roles(root, retrieval=sets, systems=systems, gates=gates)
    extract_test_gold("report after the confirmatory run", root=root)
    return systems, sets


def test_without_listed_runs_every_role_is_not_run_and_nothing_has_a_verdict(root):
    results = make(root)

    assert results["verdicts"] == {"h2": None, "h3": None, "h4": None}
    readme = (root / "README.md").read_text()
    assert "H2 (agent worth its cost): not run." in readme
    assert "**FiscalQA original**: not run." in readme
    assert differences(root) == []


def test_a_run_that_is_not_listed_never_enters(root):
    before = make(root)
    bench_run(root, "agent", "dev", right=6)
    retrieval_run(root, "fiscalqa_original", "bm25", 6)

    assert make(root) == before


def test_verdicts_come_from_the_listed_runs(root):
    full(root)

    results = make(root)

    h2, h3, h4 = (results["verdicts"][name] for name in ("h2", "h3", "h4"))
    assert (h2["verdict"], h2["agent_grounded"], h2["single_grounded"]) == ("supported", 6, 1)
    assert (h3["verdict"], h3["k"], h3["tuned_recall"]) == ("supported", 5, 1.0)
    assert h4["system"] == "agent"
    # Six shown cases cannot show an error share of 5 %, even without an error.
    assert h4["verdict"] == "insufficient_evidence"
    figures = results["figures"]
    assert figures["system.test.single_pass.grounded"]["count"] == 1
    assert figures["strata.agent.change_kind.amount"]["n"] == 6
    assert "insufficient evidence" in (root / "README.md").read_text()
    assert differences(root) == []
    assert gate_problems(root) == []


def test_a_changed_number_in_a_block_fails_the_check(root):
    make(root)
    readme = root / "README.md"
    readme.write_text(
        readme.read_text().replace(
            "Readings: <!-- report:test-readings -->0", "Readings: <!-- report:test-readings -->7"
        )
    )

    assert any("README.md" in line for line in differences(root))


def test_an_edited_figure_fails_the_check(root):
    make(root)
    drawn = root / "reports/figures/ladder.svg"
    drawn.write_text(drawn.read_text().replace("not run", "best"))

    assert any("ladder.svg" in line for line in differences(root))


def test_scoring_again_finds_a_tampered_item(root):
    run = bench_run(root, "single_pass", "dev", right=1)
    make(root)
    assert gate_problems(root) == []
    path = root / "runs" / run / "items.jsonl"
    lines = path.read_text().splitlines()
    item = json.loads(lines[-1])
    item["score"]["grounded"] = True
    path.write_text("\n".join([*lines[:-1], json.dumps(item)]) + "\n")

    assert any("scores differently" in line for line in gate_problems(root))


def test_a_tampered_ranking_changes_the_results(root):
    run = retrieval_run(root, "fiscalqa_original", "bm25", 3)
    roles(root, retrieval={"fiscalqa_original": {"bm25": run}})
    make(root)
    path = root / "runs" / run / "items.jsonl"
    path.write_text(path.read_text().replace('["other", "other"]', '["A5", "V5"]'))

    assert any("results.json" in line for line in gate_problems(root))


def test_a_test_run_of_an_unlisted_configuration_is_refused(root):
    run = bench_run(root, "agent", "test", right=6)
    (root / "data/confirmatory.json").unlink()
    roles(root, systems={"test": {"agent": [run]}})

    with pytest.raises(RoleError, match="configuration"):
        make(root)


def test_a_listed_run_that_is_absent_is_an_error_and_not_a_missing_role(root):
    roles(root, retrieval={"test": {"bm25": "retrieval-gone"}})

    with pytest.raises(RoleError, match="not there"):
        make(root)


def test_the_test_gold_keeps_no_wording_and_is_read_once(root):
    full(root)
    extract = (root / "reports/gold_test.jsonl").read_text()

    make(root)
    differences(root)

    assert "Quel était le taux" not in extract
    log = (root / "runs/test_access.log").read_text().splitlines()
    assert len(log) == 1


def test_the_scan_finds_a_hand_typed_percentage(root):
    make(root)
    readme = root / "README.md"
    readme.write_text(readme.read_text().replace("Typed text.", "We reach 97 % in 3 seconds."))

    found = [line for line in differences(root) if "typed by hand" in line]

    assert len(found) == 2


def test_the_scan_ignores_blocks_names_and_allowed_entries():
    text = "Port 8100, recall@5, bge-m3.\n<!-- report:x -->\n99 %\n<!-- /report -->\n5 s"

    assert hand_typed(text) == ["line 5: 5 s"]
    assert hand_typed(text, (("5 s", "a setting"),)) == []


@pytest.mark.parametrize(
    "text", ["<!-- report:x -->", "<!-- /report -->", "<!-- report:y -->\n<!-- /report -->"]
)
def test_a_broken_or_unknown_marker_is_an_error(text):
    with pytest.raises(ValueError, match="report"):
        fill(text, {"x": "1"})
