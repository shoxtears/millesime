"""Which system and thresholds are served, as `reports/` states it.

`reports/shipped.json` states what the evaluation decided to serve: `system`, `retriever`,
`embedder`, `gate` (the version of `reports/gate_<system>.json`, or null to serve without one) and
`evaluated`, the confirmatory run behind the decision: its id, its configuration and that
configuration's digest. It is written from the evidence, not by hand:

    python -m millesime.api.shipped --run runs/<test run id> --gate reports/gate_<system>.json
    python -m millesime.api.shipped --run runs/<test run id> --no-gate

A named gate is served as it was measured or the server does not start. Live mode also needs what
it runs to be what that run ran.

Until the file exists the single pass is served, as the protocol keeps it unless the agent is
shown to be better, with the gate file if there is one and it is sound.
"""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, get_args

from pydantic import BaseModel

from millesime.abstain.gate import (
    Gate,
    calibrated_for,
    calibrated_on,
    intact,
    issued_for,
    load_gate,
)
from millesime.agent.common import MODEL, PASSAGES
from millesime.agent.confirmatory import Configuration
from millesime.agent.evaluate import configuration
from millesime.agent.graph import COST_LIMIT_USD
from millesime.api.settings import ApiSettings
from millesime.evals.runs import RunManifest

SystemName = Literal["single_pass", "agent"]


class Choice(BaseModel, frozen=True):
    system: SystemName = "single_pass"
    retriever: str = "hybrid+rerank"
    embedder: str = "BAAI/bge-m3"


@dataclass(frozen=True)
class Shipped:
    choice: Choice
    decided: bool
    """False while no `shipped.json` exists."""
    gate: Gate | None
    differs: str = ""
    """How what is served differs from the evaluated run; empty when it does not."""
    gate_refused: str = ""
    """Why a gate file that is there is not applied."""

    @property
    def digest(self) -> str:
        """Of the served configuration: what a recording must have been made with."""
        return served_configuration(self.choice).digest


class _Evaluated(BaseModel, frozen=True):
    run_id: str
    digest: str
    configuration: Configuration
    """As the run ran it, so that the digest is the one its id ends with."""


class _ShippedFile(BaseModel, frozen=True):
    # No defaults: leaving something out is not a decision about it.
    system: SystemName
    retriever: str
    embedder: str
    gate: str | None
    evaluated: _Evaluated


class _RunConfig(BaseModel):
    """What `agent.evaluate` leaves in `config.json`, as far as it is read here."""

    embedder: str
    configuration: Configuration


def served_configuration(choice: Choice) -> Configuration:
    """What the live server runs, described as the evaluation describes a run."""
    settings = argparse.Namespace(
        system=choice.system,
        retriever=choice.retriever,
        embedder=choice.embedder,
        model=MODEL,
        passages=PASSAGES,
        cost_limit=COST_LIMIT_USD,
        sample=0,
        first_cases=None,
    )
    return calibrated_for(configuration(settings))


def not_evaluated(shipped: Shipped, reports: Path) -> str:
    """Why what would be served live is not what was evaluated; empty when it is."""
    if not shipped.decided:
        return f"{reports}/shipped.json does not exist: nothing is decided"
    return f"what would be served {shipped.differs}" if shipped.differs else ""


def load_shipped(reports: Path) -> Shipped:
    path = reports / "shipped.json"
    if not path.is_file():
        return _undecided(reports)
    stated = _ShippedFile.model_validate_json(path.read_bytes(), extra="forbid")
    choice = Choice(system=stated.system, retriever=stated.retriever, embedder=stated.embedder)
    record = stated.evaluated
    ran = record.configuration
    if record.digest != ran.digest or not record.run_id.endswith(f"-{record.digest}"):
        raise ValueError(
            f"{path}: the digest {record.digest} is not that of the recorded configuration and "
            f"run {record.run_id}; write the file again"
        )
    gate = None
    if stated.gate is not None:
        if ran.gate not in (None, stated.gate):
            raise ValueError(f"run {record.run_id} was listed with the gate {ran.gate}")
        gate = _named_gate(reports, choice, stated.gate)
    fields = _differing(served_configuration(choice), ran)
    differs = f"differs from run {record.run_id} in: {fields}" if fields else ""
    return Shipped(choice, True, gate, differs=differs)


def _undecided(reports: Path) -> Shipped:
    choice = Choice()
    path = reports / f"gate_{choice.system}.json"
    if not path.is_file():
        return Shipped(choice, False, None)
    try:
        gate = load_gate(path)
    except ValueError:
        return Shipped(choice, False, None, gate_refused=f"{path} cannot be read as a gate")
    if problem := _unsound(path, gate, choice, gate.version):
        return Shipped(choice, False, None, gate_refused=problem)
    return Shipped(choice, False, gate)


def _named_gate(reports: Path, choice: Choice, version: str) -> Gate:
    path = reports / f"gate_{choice.system}.json"
    if not path.is_file():
        raise ValueError(f"shipped.json names the gate {version}, but {path} is missing")
    gate = load_gate(path)
    if problem := _unsound(path, gate, choice, version):
        raise ValueError(problem)
    return gate


def _unsound(path: Path, gate: Gate, choice: Choice, version: str) -> str:
    """Why the gate of `path` may not be applied to what `choice` serves; empty when it may."""
    if not issued_for(gate, choice.system):
        return f"{path} is the gate of {gate.system}, not of {choice.system}"
    if not intact(gate, version):
        return f"the content of {path} is not that of the gate {version}"
    if not calibrated_on(gate, [served_configuration(choice)]):
        return (
            f"the gate {version} was calibrated on runs of another configuration than the "
            "one served"
        )
    return ""


def _differing(served: Configuration, ran: Configuration) -> str:
    """The names of the fields that change what is answered and differ."""
    evaluated = calibrated_for(ran).model_dump()
    return ", ".join(k for k, v in served.model_dump().items() if v != evaluated[k])


def _from_run(directory: Path, reports: Path, gate_path: Path | None) -> _ShippedFile:
    """What `shipped.json` may say on the evidence of one run; SystemExit says why not."""
    manifest = RunManifest.model_validate_json((directory / "manifest.json").read_bytes())
    run = manifest.run_id
    if run != directory.name:
        raise SystemExit(f"{directory} holds the record of another run, {run}")
    if manifest.split != "test":
        raise SystemExit(f"{run} is not on the test split: it ran on {manifest.split}")
    if manifest.git_dirty:
        raise SystemExit(f"{run} came from a changed tree: no commit holds the code it ran")
    config = _RunConfig.model_validate_json((directory / "config.json").read_bytes())
    ran = config.configuration
    if not run.endswith(f"-{ran.digest}"):
        raise SystemExit(f"{run} does not end with the digest of its configuration, {ran.digest}")
    if ran.system not in get_args(SystemName) or ran.retriever is None:
        raise SystemExit(f"{run} ran {ran.system}, which is not a system the server has")
    choice = Choice.model_validate(
        {"system": ran.system, "retriever": ran.retriever, "embedder": config.embedder}
    )
    if fields := _differing(served_configuration(choice), ran):
        raise SystemExit(f"this code does not serve what {run} ran; it differs in: {fields}")
    version = None
    if gate_path is not None:
        expected = reports / f"gate_{choice.system}.json"
        if gate_path.resolve() != expected.resolve():
            raise SystemExit(f"the server reads the gate from {expected}, not from {gate_path}")
        gate = load_gate(gate_path)
        version = gate.version
        if problem := _unsound(gate_path, gate, choice, version):
            raise SystemExit(problem)
        if ran.gate not in (None, version):
            raise SystemExit(f"{run} was listed with the gate {ran.gate}, not {version}")
    return _ShippedFile(
        system=choice.system,
        retriever=choice.retriever,
        embedder=choice.embedder,
        gate=version,
        evaluated=_Evaluated(run_id=run, digest=ran.digest, configuration=ran),
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m millesime.api.shipped",
        description="Write reports/shipped.json from a confirmatory run.",
    )
    parser.add_argument("--run", type=Path, required=True, help="runs/<test run id>")
    parser.add_argument("--reports", type=Path, default=ApiSettings.load().reports)
    safety = parser.add_mutually_exclusive_group(required=True)
    safety.add_argument("--gate", type=Path, help="reports/gate_<system>.json")
    safety.add_argument("--no-gate", action="store_true", help="the evaluation decided for none")
    arguments = parser.parse_args(argv)
    stated = _from_run(arguments.run, arguments.reports, arguments.gate)
    path = arguments.reports / "shipped.json"
    path.write_text(stated.model_dump_json(indent=2) + "\n")
    print(f"written: {path}")


if __name__ == "__main__":
    main()
