"""Which system and thresholds are served, as `reports/` states it.

`reports/shipped.json` names the system once the evaluation has decided, and its `gate` the
version of `reports/gate_<system>.json` that goes with it, or null when the evaluation decided to
serve without one. A named gate is served as it was measured or the server does not start.

Until then the single pass is served, as the protocol keeps it unless the agent is shown to be
better, with the gate file if there is one.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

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


class _ShippedFile(Choice, frozen=True):
    # No default: leaving the gate out is not a decision to have none.
    gate: str | None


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


def load_shipped(reports: Path) -> Shipped:
    path = reports / "shipped.json"
    if not path.is_file():
        choice = Choice()
        found = reports / f"gate_{choice.system}.json"
        gate = load_gate(found) if found.is_file() else None
        if gate is not None and not issued_for(gate, choice.system):
            raise ValueError(f"{found} was fitted for {gate.system!r}, not {choice.system!r}")
        return Shipped(choice, False, gate)
    stated = _ShippedFile.model_validate_json(path.read_bytes())
    choice = Choice.model_validate(stated.model_dump(exclude={"gate"}))
    gate = None if stated.gate is None else _named_gate(reports, choice, stated.gate)
    return Shipped(choice, True, gate)


def _named_gate(reports: Path, choice: Choice, version: str) -> Gate:
    path = reports / f"gate_{choice.system}.json"
    if not path.is_file():
        raise ValueError(f"shipped.json names the gate {version}, but {path} is missing")
    gate = load_gate(path)
    if not issued_for(gate, choice.system):
        raise ValueError(f"{path} is the gate of {gate.system}, not of {choice.system}")
    if not intact(gate, version):
        raise ValueError(f"the content of {path} is not that of the gate {version}")
    if not calibrated_on(gate, [served_configuration(choice)]):
        raise ValueError(
            f"the gate {version} was calibrated on runs of another configuration than the "
            "one served"
        )
    return gate
