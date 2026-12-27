"""What the gate reads of a run: the reranker, the verifier, the date and a second sample."""

from collections.abc import Sequence

from pydantic import BaseModel

from millesime.agent.outcome import HitRef, Outcome
from millesime.answer.verifier import Versions, verify
from millesime.quantities import parse_quantity, same_quantity
from millesime.schema import Claim


class Features(BaseModel, frozen=True):
    top_score: float
    margin: float
    violations: int
    repaired: bool
    date_confidence: float
    agreement: float


def features(outcome: Outcome, second: Outcome) -> Features:
    """`second` is the other sample of the same system on the same question."""
    top, margin = _ranking(outcome)
    return Features(
        top_score=top,
        margin=margin,
        violations=len(outcome.violations),
        repaired=any(step.node == "repair" for step in outcome.steps),
        date_confidence=outcome.as_of.confidence,
        agreement=float(_agree(outcome, second)),
    )


def checked(outcome: Outcome, store: Versions) -> Outcome:
    """The outcome with the verifier's violations.

    The single pass has no verify step, and the safety layer must hold it to the same checks
    as the agent. No model is called.
    """
    answer = outcome.answer
    if answer is None or answer.action != "answer":
        return outcome
    if any(step.node == "verify" for step in outcome.steps):
        return outcome
    violations = verify(answer, outcome.as_of, store, question=outcome.question)
    return outcome.model_copy(update={"violations": tuple(violations)})


def _ranking(outcome: Outcome) -> tuple[float, float]:
    """Best article score and its lead over the second; the lower of two compared dates."""
    if outcome.as_of.kind != "compare":
        return _top_and_margin(outcome.hits)
    per_date = [
        _top_and_margin([hit for hit in outcome.hits if hit.on == on]) for on in outcome.as_of.dates
    ]
    return min(top for top, _ in per_date), min(margin for _, margin in per_date)


def _top_and_margin(hits: Sequence[HitRef]) -> tuple[float, float]:
    """A looked-up passage has no score and does not count."""
    best: dict[str, float] = {}
    for hit in hits:
        if hit.score is not None:
            best[hit.cid] = max(hit.score, best.get(hit.cid, hit.score))
    scores = [*sorted(best.values(), reverse=True), 0.0, 0.0]
    return scores[0], scores[0] - scores[1]


def _agree(first: Outcome, second: Outcome) -> bool:
    """Both answer with the same amounts for the same dates and versions."""
    a, b = first.answer, second.answer
    if a is None or b is None or a.action != "answer" or b.action != "answer":
        return False
    return all(any(_same(x, y) for y in b.claims) for x in a.claims) and all(
        any(_same(x, y) for x in a.claims) for y in b.claims
    )


def _same(a: Claim, b: Claim) -> bool:
    if (a.on, a.version_id) != (b.on, b.version_id):
        return False
    read_a, read_b = parse_quantity(a.value, a.unit), parse_quantity(b.value, b.unit)
    if read_a is None or read_b is None:
        return (a.value, a.unit) == (b.value, b.unit)
    return same_quantity(read_a, read_b)
