"""Lists a fitted gate in `data/confirmatory.json`, before the test set is opened."""

from pathlib import Path

from millesime.abstain.gate import load_gate
from millesime.evals.confirmatory import add_listed, listed
from millesime.report.roles import GateEntry, RoleError


def list_gate(system: str, *, root: Path = Path(".")) -> str:
    """One gate per system: a second version would leave the choice open until after the test."""
    gate = load_gate(root / "reports" / f"gate_{system}.json")
    entry = GateEntry(system=system, version=gate.version)
    others = [
        e
        for e in map(GateEntry.model_validate, listed("gates", root=root))
        if e.system == system and e != entry
    ]
    if others:
        raise RoleError(f"another gate of {system} is listed already: {others[0].version}")
    add_listed("gates", entry, root=root)
    return f"{system} gate {gate.version} is listed; commit data/confirmatory.json"
