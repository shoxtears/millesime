"""Recorded runs: what recorded mode replays. The verifier judges them again before showing."""

from datetime import date
from pathlib import Path

from pydantic import BaseModel

from millesime.agent.outcome import Outcome
from millesime.quantities import normalise


class Recorded(BaseModel, frozen=True):
    """One question on one date. `second` is the other sample a gate compares with."""

    id: str
    question: str
    today: date
    shipped: Outcome
    second: Outcome | None
    current_text: Outcome


class Recordings(BaseModel, frozen=True):
    """`system` is the shipped system when they were made; another one must not replay them."""

    system: str = ""
    entries: tuple[Recorded, ...] = ()

    def find(self, question: str, today: date) -> Recorded | None:
        wanted = _key(question)
        return next(
            (e for e in self.entries if e.today == today and _key(e.question) == wanted), None
        )


def load_recordings(path: Path) -> Recordings:
    """Empty when nothing has been recorded yet."""
    return Recordings.model_validate_json(path.read_bytes()) if path.is_file() else Recordings()


def save_recordings(recordings: Recordings, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.part")
    partial.write_text(recordings.model_dump_json(indent=1) + "\n")
    partial.replace(path)


def _key(question: str) -> str:
    """Spacing, case and a final question mark do not make another question."""
    return normalise(question).casefold().rstrip(" ?")
