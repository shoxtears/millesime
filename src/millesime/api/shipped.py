"""Which system and thresholds are served, as `reports/` states it.

`reports/shipped.json` names the system once the evaluation has decided; until then the single
pass is served, as the protocol keeps it unless the agent is shown to be better. The gate is
`reports/gate_<system>.json`, when one has been fitted.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from millesime.abstain.gate import Gate, load_gate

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


def load_shipped(reports: Path) -> Shipped:
    path = reports / "shipped.json"
    decided = path.is_file()
    choice = Choice.model_validate_json(path.read_bytes()) if decided else Choice()
    gate_path = reports / f"gate_{choice.system}.json"
    gate = load_gate(gate_path) if gate_path.is_file() else None
    if gate is not None and gate.system != choice.system:
        raise ValueError(f"{gate_path} was fitted for {gate.system!r}, not {choice.system!r}")
    return Shipped(choice, decided, gate)
