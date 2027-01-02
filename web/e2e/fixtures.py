"""Write the recordings the browser tests replay: the committed ones, plus what the tests must
see whatever those hold: a question back, a refusal, and a current text with another amount.

Needs the database, to quote the article in force today.

    python web/e2e/fixtures.py OUTPUT [COMMITTED]
"""

import sys
from datetime import date
from pathlib import Path

import psycopg

from millesime.agent.outcome import Outcome, Step
from millesime.config import Settings
from millesime.dates import AsOf
from millesime.demo.recordings import Recorded, load_recordings, save_recordings
from millesime.quantities import find_quantities, normalise, same_quantity
from millesime.schema import Action, Answer, Claim
from millesime.store.query import Store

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


def _differing(recorded: Recorded, store: Store, today: date) -> Recorded:
    """A recorded dated answer, beside another amount quoted from the text of today."""
    dated = recorded.shipped.answer
    assert dated is not None
    old = dated.claims[0]
    version = store.version(old.version_id)
    assert version is not None
    current = store.in_force(version.cid, today)
    assert current is not None
    text = normalise(current.text)
    was = find_quantities(normalise(version.text))
    found = next(
        q
        for q in find_quantities(text)
        if q.unit in ("EUR", "%") and not any(same_quantity(q, other) for other in was)
    )
    quote = text[text.find(" ", max(found.start - 80, 0)) + 1 : found.end]
    claim = Claim(
        on=today,
        version_id=current.version_id,
        subject="montant",
        condition="",
        value=found.raw,
        unit="%" if found.unit == "%" else "€",
        quote=quote,
    )
    question = f"{recorded.question} Merci."
    shipped = recorded.shipped.model_copy(update={"question": question})
    now = _outcome(question, "refuse", "", today).model_copy(
        update={"answer": Answer(action="answer", claims=(claim,))}
    )
    return Recorded(
        id="fixture-differs",
        question=question,
        today=today,
        shipped=shipped,
        second=None,
        current_text=now,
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
    dated = next(
        e
        for e in recordings.entries
        if e.shipped.answer and e.shipped.answer.claims and not e.shipped.violations
    )
    with psycopg.connect(Settings.load().database_url, autocommit=True) as connection:
        differing = _differing(dated, Store(connection), today)
    entries = (*recordings.entries, *extra, differing)
    save_recordings(recordings.model_copy(update={"entries": entries}), target)


if __name__ == "__main__":
    main()
