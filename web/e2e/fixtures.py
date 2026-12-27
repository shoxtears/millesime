"""Write the recordings the browser tests replay: the committed ones, plus a question back and a
refusal, which the demo questions do not produce.

    python web/e2e/fixtures.py OUTPUT [COMMITTED]
"""

import sys
from datetime import date
from pathlib import Path

from millesime.agent.outcome import Outcome, Step
from millesime.config import Settings
from millesime.dates import AsOf
from millesime.demo.recordings import Recorded, load_recordings, save_recordings
from millesime.schema import Action, Answer

_EXTRA: tuple[tuple[str, str, Action, str], ...] = (
    (
        "fixture-ask",
        "Quel est le taux normal de l'impôt sur les sociétés ?",
        "ask",
        "Pour quelle date souhaitez-vous connaître ce taux ?",
    ),
    (
        "fixture-refuse",
        "Quel était le montant de la taxe sur les licornes au 1er mars 2012 ?",
        "refuse",
        "Aucun texte du corpus ne traite de cette taxe.",
    ),
)


def _outcome(question: str, action: Action, reason: str, today: date) -> Outcome:
    missing = action == "ask"
    return Outcome(
        question=question,
        as_of=AsOf(
            kind="missing" if missing else "point",
            dates=() if missing else (today,),
            evidence=(),
            confidence=1.0,
            source="parser",
        ),
        answer=Answer(action=action, reason=reason),
        violations=(),
        hits=(),
        steps=(
            Step(
                node="resolve_date",
                summary="No date in the question" if missing else "Read the date",
                detail={},
                cost_nanousd=0,
                latency_ms=1,
            ),
        ),
        cost_nanousd=0,
        latency_ms=1,
        stopped_by=None,
    )


def main() -> None:
    target = Path(sys.argv[1])
    committed = Path(sys.argv[2] if len(sys.argv) > 2 else "demo/recorded.json")
    recordings = load_recordings(committed)
    if not recordings.entries:
        raise SystemExit(f"{committed} holds no recording: run `make demo-record` first")
    today = Settings.load().today
    extra = tuple(
        Recorded(
            id=name,
            question=question,
            today=today,
            shipped=(outcome := _outcome(question, action, reason, today)),
            second=None,
            current_text=outcome,
        )
        for name, question, action, reason in _EXTRA
    )
    save_recordings(recordings.model_copy(update={"entries": recordings.entries + extra}), target)


if __name__ == "__main__":
    main()
