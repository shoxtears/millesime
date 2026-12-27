"""The French text a reader sees: fixed sentences around the fields of the claims."""

from datetime import date, timedelta

from millesime.answer.verifier import Versions, warnings
from millesime.data.corpus import CODE_NAMES
from millesime.quantities import find_quantities, normalise
from millesime.schema import Answer, Claim
from millesime.store.query import ArticleVersion

_MONTHS = (
    "janvier",
    "février",
    "mars",
    "avril",
    "mai",
    "juin",
    "juillet",
    "août",
    "septembre",
    "octobre",
    "novembre",
    "décembre",
)


def render(answer: Answer, store: Versions) -> str:
    if answer.action == "ask":
        return f"Une précision est nécessaire. {answer.reason}".strip()
    if answer.action == "refuse":
        return f"Je ne peux pas répondre à partir du corpus. {answer.reason}".strip()
    parts = [_sentences(claim, store) for claim in answer.claims]
    for notice in warnings(answer, store):
        version = _cited(answer.claims[notice.claim], store)
        parts.append(f"Attention, note de l'article {version.num} : {notice.nota}")
    return "\n\n".join(parts)


def _sentences(claim: Claim, store: Versions) -> str:
    version = _cited(claim, store)
    subject = ", ".join(part for part in (claim.subject, claim.condition) if part)
    amount = claim.value if find_quantities(claim.value) else f"{claim.value} {claim.unit}"
    code = CODE_NAMES.get(version.code_id, version.code_id)
    if version.valid_to is None:
        validity = f"depuis le {_french(version.valid_from)}"
    else:
        last = version.valid_to - timedelta(days=1)
        validity = f"du {_french(version.valid_from)} au {_french(last)}"
    return (
        f"Au {_french(claim.on)}, {subject} : {amount}.\n"
        f"Source : article {version.num} ({code}), version en vigueur {validity} : "
        f"« {normalise(claim.quote)} »"
    )


def _cited(claim: Claim, store: Versions) -> ArticleVersion:
    """The cited version over the period that holds the date of the claim, if one does."""
    version = store.version(claim.version_id)
    if version is None:
        raise ValueError(f"unknown version: {claim.version_id}")
    current = store.in_force(version.cid, claim.on)
    return current if current and current.version_id == claim.version_id else version


def _french(day: date) -> str:
    number = "1er" if day.day == 1 else str(day.day)
    return f"{number} {_MONTHS[day.month - 1]} {day.year}"
