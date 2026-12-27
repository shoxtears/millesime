"""Hand-made outcomes and feature rows."""

from datetime import date

from pydantic import JsonValue

from millesime.abstain.features import Features
from millesime.agent.outcome import HitRef, Outcome, Step
from millesime.answer.verifier import Violation, ViolationCode
from millesime.dates import AsOf
from millesime.schema import Answer, Claim

QUOTE = "Le taux de la taxe sur les jardins est fixé à 12 % de la valeur."
ON = date(2012, 3, 1)


def claim(value: str = "12", on: date = ON, version_id: str = "OLD900", unit: str = "%") -> Claim:
    return Claim(
        on=on,
        version_id=version_id,
        subject="taux",
        condition="",
        value=value,
        unit=unit,
        quote=QUOTE,
    )


def answered(*claims: Claim) -> Answer:
    return Answer(action="answer", claims=claims or (claim(),))


def hit(
    cid: str, score: float | None, version_id: str | None = None, rank: int = 1, on: date = ON
) -> HitRef:
    """A looked-up passage is the one without a score."""
    return HitRef(
        cid=cid,
        version_id=version_id or f"V-{cid}",
        chunk_hash="ab",
        rank=rank,
        score=score,
        on=on,
        origin="lookup" if score is None else "search",
    )


def step(node: str, **detail: JsonValue) -> Step:
    return Step(node=node, summary="", detail=detail, cost_nanousd=0, latency_ms=0)


def outcome(
    answer: Answer | None = None,
    *,
    hits: tuple[HitRef, ...] = (),
    steps: tuple[Step, ...] = (),
    violations: int = 0,
    dates: tuple[date, ...] = (ON,),
    confidence: float = 0.9,
    question: str = "Quel était le taux au 1er mars 2012 ?",
) -> Outcome:
    kind = "compare" if len(dates) > 1 else "point"
    as_of = AsOf(kind=kind, dates=dates, evidence=(), confidence=confidence, source="parser")
    return Outcome(
        question=question,
        as_of=as_of,
        answer=answer,
        violations=tuple(
            Violation(code=ViolationCode.QUOTE_TOO_SHORT, claim=0, detail="x")
            for _ in range(violations)
        ),
        hits=hits,
        steps=steps,
        cost_nanousd=0,
        latency_ms=0,
        stopped_by="done",
    )


def features(
    top_score: float = 0.5,
    *,
    margin: float = 0.1,
    violations: int = 0,
    repaired: bool = False,
    date_confidence: float = 0.9,
    agreement: float = 1.0,
) -> Features:
    return Features(
        top_score=top_score,
        margin=margin,
        violations=violations,
        repaired=repaired,
        date_confidence=date_confidence,
        agreement=agreement,
    )
