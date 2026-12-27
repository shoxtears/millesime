"""The server serves the safety layer the evaluation measured, or it does not start."""

import json
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from millesime.abstain.gate import Gate, calibrated_for, save_gate, stamp
from millesime.agent.evaluate import configuration, parse_arguments
from millesime.api.__main__ import build_app
from millesime.api.settings import ApiSettings
from millesime.api.shipped import Choice, SystemName, load_shipped, served_configuration
from millesime.api.shipped import main as shipped_main
from millesime.config import Settings
from millesime.evals.runs import RunManifest


def gate(system: SystemName = "single_pass", **changed):
    served = served_configuration(Choice(system=system))
    return stamp(
        Gate(
            system=system,
            features=("agreement",),
            means=(0.0,),
            scales=(1.0,),
            weights=(-10.0,),
            intercept=5.0,
            threshold=0.5,
            configuration=served.model_copy(update=changed),
            version="",
        )
    )


def evaluated(system: SystemName = "single_pass", version=None, **changed):
    """The record of the run: its configuration as it ran, gate included, and its digest."""
    served = served_configuration(Choice(system=system))
    ran = served.model_copy(update={"gate": version, **changed})
    return {
        "run_id": f"agent-20270101T000000-test-{system}-{ran.digest}",
        "digest": ran.digest,
        "configuration": ran.model_dump(mode="json"),
    }


def stated(version=None, system: SystemName = "single_pass"):
    choice = Choice(system=system)
    return {
        **choice.model_dump(),
        "gate": version,
        "evaluated": evaluated(system, version),
    }


def write(reports, content):
    reports.mkdir(exist_ok=True)
    (reports / "shipped.json").write_text(json.dumps(content))


def ship(reports, version, fitted=None, system: SystemName = "single_pass"):
    write(reports, stated(version, system))
    if fitted:
        save_gate(fitted, reports / f"gate_{system}.json")


@pytest.mark.parametrize("system", ["single_pass", "agent"])
def test_the_served_configuration_is_the_one_the_evaluation_runs(system):
    run = configuration(parse_arguments(["--system", system, "--split", "dev"]))

    assert served_configuration(Choice(system=system)) == calibrated_for(run)


def test_the_named_gate_is_served(tmp_path):
    fitted = gate()
    ship(tmp_path, fitted.version, fitted)

    assert load_shipped(tmp_path).gate == fitted


def test_no_gate_is_a_decision_that_is_written_down(tmp_path):
    ship(tmp_path, None, gate())

    assert load_shipped(tmp_path).gate is None


@pytest.mark.parametrize("key", ["system", "retriever", "embedder", "gate", "evaluated"])
def test_shipped_states_everything(tmp_path, key):
    content = stated()
    del content[key]
    write(tmp_path, content)

    with pytest.raises(ValueError, match=key):
        load_shipped(tmp_path)


@pytest.mark.parametrize("where", [(), ("evaluated",), ("evaluated", "configuration")])
def test_a_misspelled_key_is_not_passed_over(tmp_path, where):
    content = stated()
    part = content
    for key in where:
        part = part[key]
    part["retreiver"] = "bm25"
    write(tmp_path, content)

    with pytest.raises(ValueError, match="retreiver"):
        load_shipped(tmp_path)


def another_retriever():
    return stated() | {"retriever": "bm25"}


def other_passages():
    return stated() | {"evaluated": evaluated(passages=3)}


@pytest.mark.parametrize(
    ("content", "field"), [(another_retriever, "retriever"), (other_passages, "passages")]
)
def test_live_mode_refuses_what_was_not_evaluated(tmp_path, live, content, field):
    write(tmp_path, content())

    with pytest.raises(ValueError, match=field):
        build_app(Settings(), ApiSettings(mode="live", reports=tmp_path))

    for api in (
        ApiSettings(mode="live", reports=tmp_path, experimental=True),
        ApiSettings(reports=tmp_path),
    ):
        said = health(api)["shipped_by"]
        assert "differs" in said
        assert field in said


def test_a_record_that_was_edited_is_refused(tmp_path):
    content = stated()
    content["evaluated"]["configuration"]["passages"] = 3
    write(tmp_path, content)

    with pytest.raises(ValueError, match="digest"):
        load_shipped(tmp_path)


def test_the_gate_is_the_one_the_run_was_listed_with(tmp_path):
    fitted = gate()
    ship(tmp_path, fitted.version, fitted)
    content = stated(fitted.version) | {"evaluated": evaluated(version="0123456789ab")}
    write(tmp_path, content)

    with pytest.raises(ValueError, match="0123456789ab"):
        load_shipped(tmp_path)


def missing(reports):
    ship(reports, gate().version)


def edited(reports):
    fitted = gate()
    ship(reports, fitted.version, fitted.model_copy(update={"threshold": 0.01}))


def another_version(reports):
    ship(reports, "0123456789ab", gate())


def another_system(reports):
    fitted = gate("agent")
    reports.mkdir(exist_ok=True)
    ship(reports, fitted.version)
    save_gate(fitted, reports / "gate_single_pass.json")


def another_configuration(reports):
    fitted = gate(passages=3)
    ship(reports, fitted.version, fitted)


@pytest.mark.parametrize(
    ("broken", "said"),
    [
        (missing, "missing"),
        (edited, "content"),
        (another_version, "content"),
        (another_system, "agent"),
        (another_configuration, "configuration"),
    ],
)
@pytest.mark.parametrize("mode", ["recorded", "live"])
def test_startup_fails_on_any_other_gate(tmp_path, monkeypatch, broken, said, mode):
    monkeypatch.setattr("millesime.api.live.live_backend", lambda *a: pytest.fail("started"))
    broken(tmp_path)

    with pytest.raises(ValueError, match=said):
        build_app(Settings(), ApiSettings(mode=mode, reports=tmp_path))


@pytest.fixture
def live(monkeypatch):
    def backend(settings, api, shipped):
        return SimpleNamespace(mode="live", shipped=shipped)

    monkeypatch.setattr("millesime.api.live.live_backend", backend)


def health(api):
    return TestClient(build_app(Settings(), api)).get("/health").json()


def test_live_mode_without_a_decision_has_to_be_asked_for(tmp_path, live):
    with pytest.raises(ValueError, match="MILLESIME_API_EXPERIMENTAL"):
        build_app(Settings(), ApiSettings(mode="live", reports=tmp_path))

    said = health(ApiSettings(mode="live", reports=tmp_path, experimental=True))

    assert "experimental" in said["shipped_by"]


def test_recorded_mode_without_a_decision_says_that_nothing_is_decided(tmp_path):
    assert "not yet decided" in health(ApiSettings(reports=tmp_path))["shipped_by"]


def test_live_mode_with_a_decision_needs_no_setting(tmp_path, live):
    ship(tmp_path, None)

    assert health(ApiSettings(mode="live", reports=tmp_path))["shipped_by"] == (
        "reports/shipped.json"
    )


def edited_file(reports):
    fitted = gate()
    save_gate(fitted.model_copy(update={"threshold": 0.01}), reports / "gate_single_pass.json")


def fitted_otherwise(reports):
    save_gate(gate(passages=3), reports / "gate_single_pass.json")


def fitted_for_the_agent(reports):
    save_gate(gate("agent"), reports / "gate_single_pass.json")


def unreadable(reports):
    (reports / "gate_single_pass.json").write_text("{")


@pytest.mark.parametrize(
    ("broken", "said"),
    [
        (edited_file, "content"),
        (fitted_otherwise, "configuration"),
        (fitted_for_the_agent, "agent"),
        (unreadable, "read"),
    ],
)
def test_without_a_decision_an_unsound_gate_is_not_applied(tmp_path, broken, said):
    broken(tmp_path)

    assert load_shipped(tmp_path).gate is None
    body = health(ApiSettings(reports=tmp_path))
    assert body["threshold"] is None
    assert "not served" in body["gate"]
    assert said in body["gate"]


def test_without_a_decision_a_sound_gate_is_applied(tmp_path):
    fitted = gate()
    save_gate(fitted, tmp_path / "gate_single_pass.json")

    assert health(ApiSettings(reports=tmp_path))["gate"] == fitted.version


def run_record(root, version=None, *, split="test", dirty=False, suffix=None, **changed):
    """A run directory as `agent.evaluate` leaves it, and the reports beside it."""
    record = evaluated(version=version, **changed)
    run_id = f"agent-20270101T000000-{split}-single_pass-{suffix or record['digest']}"
    directory = root / "runs" / run_id
    directory.mkdir(parents=True)
    manifest = RunManifest(
        run_id=run_id,
        created_at=datetime(2027, 1, 1, tzinfo=UTC),
        git_commit="abc",
        git_dirty=dirty,
        dataset_sha256={},
        arm="single_pass:hybrid+rerank",
        model_ids=(),
        prompts_hash="",
        seed=0,
        split=split,
        cost_nano_usd=0,
        latency_p50_s=0.0,
        latency_p95_s=0.0,
    )
    (directory / "manifest.json").write_text(manifest.model_dump_json())
    settings = {"embedder": "BAAI/bge-m3", "configuration": record["configuration"]}
    (directory / "config.json").write_text(json.dumps(settings))
    (root / "reports").mkdir(exist_ok=True)
    return directory


def command(root, directory, *gate_option):
    shipped_main(["--run", str(directory), "--reports", str(root / "reports"), *gate_option])


@pytest.mark.parametrize("with_gate", [True, False])
def test_the_command_writes_a_file_that_is_served(tmp_path, live, with_gate):
    fitted = gate()
    directory = run_record(tmp_path, fitted.version)
    path = tmp_path / "reports" / "gate_single_pass.json"
    save_gate(fitted, path)

    command(tmp_path, directory, *(["--gate", str(path)] if with_gate else ["--no-gate"]))

    shipped = load_shipped(tmp_path / "reports")
    assert (shipped.gate, shipped.differs) == (fitted if with_gate else None, "")
    written = json.loads((tmp_path / "reports" / "shipped.json").read_text())
    assert written["evaluated"]["run_id"] == directory.name
    assert directory.name.endswith(written["evaluated"]["digest"])


@pytest.mark.parametrize(
    ("record", "said"),
    [
        ({"split": "dev"}, "test split"),
        ({"dirty": True}, "changed tree"),
        ({"suffix": "000000000000"}, "digest"),
        ({"passages": 3}, "passages"),
    ],
)
def test_the_command_refuses_a_run_that_is_no_evidence(tmp_path, record, said):
    directory = run_record(tmp_path, **record)

    with pytest.raises(SystemExit, match=said):
        command(tmp_path, directory, "--no-gate")

    assert not (tmp_path / "reports" / "shipped.json").exists()


@pytest.mark.parametrize(
    ("fitted", "said"),
    [(lambda: gate(passages=3), "configuration"), (lambda: gate("agent"), "agent")],
)
def test_the_command_refuses_a_gate_of_another_configuration(tmp_path, fitted, said):
    other = fitted()
    directory = run_record(tmp_path, other.version)
    path = tmp_path / "reports" / "gate_single_pass.json"
    save_gate(other, path)

    with pytest.raises(SystemExit, match=said):
        command(tmp_path, directory, "--gate", str(path))

    assert not (tmp_path / "reports" / "shipped.json").exists()


def test_the_command_needs_a_word_on_the_gate(tmp_path):
    directory = run_record(tmp_path)

    with pytest.raises(SystemExit):
        command(tmp_path, directory)
