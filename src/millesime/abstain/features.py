"""What the gate reads of a run: the reranker, the verifier, the date and a second sample."""

from datetime import date

from pydantic import BaseModel

from millesime.agent.outcome import HitRef, Outcome
from millesime.answer.verifier import Versions, verify
from millesime.quantities import parse_quantity, same_quantity
from millesime.schema import Claim

# `millesime.agent.lookup` gives an article fetched by its number this score: it was not ranked.
_LOOKED_UP_SCORE = 1.0


class Features(BaseModel, frozen=True):
    top_score: float
    margin: float
    violations: int
    repaired: bool
    date_confidence: float
    agreement: float


class _Passage(BaseModel):
    """What is read of the records `millesime.agent` keeps in its steps."""

    version_id: str
    num: str
    in_force: tuple[date, ...]


class _Answering(BaseModel):
    passages: tuple[_Passage, ...] = ()


class _Search(BaseModel):
    articles: tuple[str, ...] = ()
    found: dict[str, tuple[str, ...]] = {}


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
    hits = _ranked_hits(outcome)
    dates = outcome.as_of.dates
    if outcome.as_of.kind != "compare":
        return _top_and_margin(hits)
    # `HitRef` has no date.
    in_force = {passage.version_id: passage.in_force for passage in _read_passages(outcome)}
    per_date = [
        _top_and_margin([h for h in hits if on in in_force.get(h.version_id, dates)])
        for on in dates
    ]
    return min(top for top, _ in per_date), min(margin for _, margin in per_date)


def _top_and_margin(hits: list[HitRef]) -> tuple[float, float]:
    best: dict[str, float] = {}
    for hit in hits:
        best[hit.cid] = max(hit.score, best.get(hit.cid, hit.score))
    scores = [*sorted(best.values(), reverse=True), 0.0, 0.0]
    return scores[0], scores[0] - scores[1]


def _ranked_hits(outcome: Outcome) -> list[HitRef]:
    """The hits whose score comes from the retriever.

    An article the agent fetched by number and no search returned has a placeholder score. A
    hit is taken for one when it has that score, no search step lists its version and the run
    looked up its article number.
    """
    searched: set[str] = set()
    looked_up: set[str] = set()
    for step in outcome.steps:
        if step.node == "search":
            search = _Search.model_validate(step.detail)
            looked_up.update(search.articles)
            searched.update(line.split()[-1] for lines in search.found.values() for line in lines)
    numbers = {passage.version_id: passage.num for passage in _read_passages(outcome)}
    return [
        hit
        for hit in outcome.hits
        if hit.score != _LOOKED_UP_SCORE
        or hit.version_id in searched
        or numbers.get(hit.version_id) not in looked_up
    ]


def _read_passages(outcome: Outcome) -> list[_Passage]:
    """The passages of the answer step, which say when each version applies."""
    return [
        passage
        for step in outcome.steps
        if step.node == "answer"
        for passage in _Answering.model_validate(step.detail).passages
    ]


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
