"""What of a finished run is shown: the verifier always, the gate when one is fitted."""

from collections.abc import Sequence
from datetime import date

from millesime.abstain.features import features
from millesime.abstain.gate import ABSTAIN_REASON, Gate, decide
from millesime.agent.graph import UNVERIFIED_REASON
from millesime.agent.outcome import Outcome
from millesime.answer.rendering import render
from millesime.answer.standing import standing
from millesime.answer.verifier import Versions, Violation, verify, warnings
from millesime.api.models import (
    Action,
    Answered,
    ClaimView,
    Decision,
    StandingView,
    ViolationView,
    WarningView,
)
from millesime.data.corpus import CODE_NAMES
from millesime.quantities import find_quantities, normalise, parse_quantity, same_quantity
from millesime.schema import Answer, Claim

_LIMIT = "La réponse demande plus de recherches que ce service n'en autorise."
_FAILURE = "Aucune réponse exploitable n'a été produite."
_NOTHING = "Aucune réponse ne peut être affichée à partir du corpus."


def present(
    outcome: Outcome,
    *,
    store: Versions,
    gate: Gate | None,
    second: Outcome | None = None,
    recorded: bool = False,
    replayed: bool = False,
    asked: Sequence[date] = (),
) -> Answered:
    """`second` is the other sample of the same system; a gate shows nothing without it. `asked`
    is for the current text: each claim says whether its amount stood on those dates."""
    answer = outcome.answer
    message = ""
    violations: list[Violation] = []
    score = None
    withheld = None
    if answer is None:
        action: Action = "no_answer"
        limited = outcome.stopped_by in ("step_limit", "cost_limit")
        withheld = "limit" if limited else "failure"
        message = _LIMIT if limited else _FAILURE
    elif answer.action != "answer":
        action = answer.action
        # A model writes this reason, and nothing checks an amount in it.
        if find_quantities(normalise(answer.reason)):
            answer = Answer(action=answer.action, reason=_NOTHING)
        message = render(answer, store)
        # The agent refuses in the place of an answer its verifier rejected.
        violations = list(outcome.violations)
    else:
        violations = verify(answer, outcome.as_of, store, question=outcome.question)
        if violations:
            withheld, message = "verifier", UNVERIFIED_REASON
        elif gate is not None and second is None:
            withheld, message = "gate", ABSTAIN_REASON
        elif gate is not None and second is not None:
            measured = features(outcome.model_copy(update={"violations": ()}), second)
            score = gate.score(measured)
            if decide(answer, measured, gate) != answer:
                withheld, message = "gate", ABSTAIN_REASON
        if withheld:
            action, answer = "refuse", None
        else:
            action, message = "answer", render(answer, store)

    claims = answer.claims if answer and action == "answer" else ()
    runs = [outcome, *([second] if second else [])]
    return Answered(
        action=action,
        message=message,
        dates=outcome.as_of.dates,
        claims=tuple(_claim(claim, store, asked) for claim in claims),
        warnings=tuple(
            WarningView(claim=n.claim, version_id=n.version_id, nota=n.nota)
            for n in (warnings(answer, store) if claims and answer else [])
        ),
        violations=tuple(ViolationView(code=v.code, claim=v.claim) for v in violations),
        decision=Decision(
            shown=action == "answer",
            withheld_by=withheld,
            gate=gate.version if gate else None,
            threshold=gate.threshold if gate else None,
            score=score,
        ),
        cost_usd=sum(run.cost_nanousd for run in runs) / 1e9,
        latency_ms=sum(run.latency_ms for run in runs),
        recorded=recorded,
        replayed=replayed,
    )


def _claim(claim: Claim, store: Versions, asked: Sequence[date]) -> ClaimView:
    """Of a verified claim only: its version is the one in force on its date."""
    cited = store.version(claim.version_id)
    version = None if cited is None else store.in_force(cited.cid, claim.on)
    assert version is not None
    quote = normalise(claim.quote)
    start = _quote_start(version.text, quote, claim)
    return ClaimView(
        on=claim.on,
        cid=version.cid,
        version_id=version.version_id,
        num=version.num,
        code=CODE_NAMES.get(version.code_id, version.code_id),
        valid_from=version.valid_from,
        valid_to=version.valid_to,
        subject=claim.subject,
        condition=claim.condition,
        value=claim.value,
        unit=claim.unit,
        quote=quote,
        quote_start=start,
        quote_end=start + len(quote),
        standing=tuple(_standing(claim, version.cid, on, store) for on in asked),
    )


def _standing(claim: Claim, cid: str, on: date, store: Versions) -> StandingView:
    found = standing(store, cid, on, claim.value, claim.unit)
    version = found.version
    return StandingView(
        date=on,
        result=found.result,
        version_id=version.version_id if version else None,
        valid_from=version.valid_from if version else None,
        valid_to=version.valid_to if version else None,
    )


def _quote_start(text: str, quote: str, claim: Claim) -> int:
    """A quote may stand several times; the place to mark is one that states the amount."""
    stated = parse_quantity(claim.value, claim.unit)
    assert stated is not None
    amounts = [q for q in find_quantities(text) if same_quantity(stated, q)]
    start = text.find(quote)
    while start >= 0:
        if any(start <= q.start and q.end <= start + len(quote) for q in amounts):
            return start
        start = text.find(quote, start + 1)
    return text.find(quote)
