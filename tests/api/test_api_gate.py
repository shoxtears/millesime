"""The server serves the safety layer the evaluation measured, or it does not start."""

import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from millesime.abstain.gate import Gate, calibrated_for, save_gate, stamp
from millesime.agent.evaluate import configuration, parse_arguments
from millesime.api.__main__ import build_app
from millesime.api.settings import ApiSettings
from millesime.api.shipped import Choice, SystemName, load_shipped, served_configuration
from millesime.config import Settings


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


def ship(reports, version, fitted=None, system="single_pass"):
    reports.mkdir(exist_ok=True)
    (reports / "shipped.json").write_text(json.dumps({"system": system, "gate": version}))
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


def test_shipped_has_to_say_which_gate(tmp_path):
    (tmp_path / "shipped.json").write_text(json.dumps({"system": "single_pass"}))

    with pytest.raises(ValueError, match="gate"):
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
