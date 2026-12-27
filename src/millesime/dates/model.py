"""Ask a model which words give the day of the operation, then work the day out ourselves."""

import hashlib
import json
import re
from datetime import date
from typing import Literal

from pydantic import BaseModel, JsonValue, ValidationError

from millesime.dates.derive import Mention, derive, quoted
from millesime.dates.expressions import TODAY, fold
from millesime.dates.models import DateUnreadable
from millesime.llm import LLM, LLMRequest

_MODEL = "claude-haiku-5-5"
_EFFORT: Literal["low", "medium"] = "low"
_MAX_TOKENS = 4_000
_CONFIDENCE = 0.7
# Sample number of the second request, as in the answerer.
_RETRY_OFFSET = 100
_ASKED = "day_of_the_operation_asked_about"
_ROLES = (
    _ASKED,
    "earlier_or_other_event",
    "source_document",
    "condition_of_the_rule",
    "start_of_a_count",
    "day_the_question_is_asked",
)

_ASKING = "day_the_question_is_asked"
_COMPARING = re.compile(
    r"par\s+rapport|\bcompar|\bdifférence|\bdiff[eè]re|\bdistingu|\bévolu|\bchangé|\ben\s+regard",
    re.IGNORECASE,
)

_SYSTEM = """\
You read a question in French about tax law. The law to apply is the one of the day on which the
operation the question asks about happened. Find the words of the question that give that day.

First write `operation`: what exactly is taxed, relieved or declared in what the question asks
(for example "the resale of the house", not "the house"). Then list in `mentions` every
expression of the question that says when something happens, with its role:

- day_of_the_operation_asked_about: it gives the day of that very operation, or the day or period
  for which the question explicitly asks what the law says ("au ...", "en vigueur en ...").
- earlier_or_other_event: a purchase, inheritance, gift, opening of a plan or account, creation,
  birth, hiring, lease or contract, when the question asks about something that happens later.
- source_document: the date of a law, decree, ruling, ministerial answer, letter or form.
- condition_of_the_rule: a threshold or cut-off that decides who the rule covers.
- start_of_a_count: the day a duration is counted from, when the question asks about another day.
- day_the_question_is_asked: when it is asked or examined, if the operation has its own day.

If the operation asked about has no date in the question (a resale, withdrawal, transfer or
claim that is only announced), give no mention the first role. Never borrow the date of an
earlier event for it. A dated event that is itself what is taxed does get the first role.
Two mentions get the first role only when the question compares two days or two operations.
A phrase that only points back to a day already listed ("à cette occasion") is not a mention of
its own. A death is the operation of everything owed on the estate, including when the question
mentions the time limit for declaring it.

`words`: copied character for character from the question, one stretch of it. Include the whole
expression: the date and any duration, "veille", "lendemain", "fin", "l'année suivante" that
moves it, even when other words stand between them ("au 1er juin 2007 augmenté de deux ans",
"depuis le 5 mai 2003, soit trois ans plus tard"): the stretch then runs from the first to the
last of them and is one mention. Do not compute any date.
`counted_from`: when the words contain no date and count from another mention (for example
"six mois après son décès"), the position of that mention in the list, starting at 0; else -1.

Examples.
"J'ai acquis un studio en 2001, quelle imposition lorsque je le céderai ?": operation "sale of
the studio", "en 2001" is earlier_or_other_event, nothing gets the first role.
"Un don est consenti le 2 juin 2011 : quel abattement ?": operation "the gift", "le 2 juin 2011"
gets the first role.
"Selon la note du 3 mai 2019, quel taux pour une vente réalisée en 2008 ?": "3 mai 2019" is
source_document, "en 2008" gets the first role."""

_SCHEMA: dict[str, JsonValue] = {
    "type": "object",
    "properties": {
        "operation": {"type": "string"},
        "mentions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "words": {"type": "string"},
                    "role": {"type": "string", "enum": list(_ROLES)},
                    "counted_from": {"type": "integer"},
                },
                "required": ["words", "role", "counted_from"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["operation", "mentions"],
    "additionalProperties": False,
}


DATE_PROMPT_VERSION = hashlib.sha256(
    json.dumps([_MODEL, _EFFORT, _MAX_TOKENS, _SYSTEM, _SCHEMA], sort_keys=True).encode()
).hexdigest()[:12]


class _Mention(BaseModel):
    words: str
    role: str
    counted_from: int


class _Reply(BaseModel):
    operation: str
    mentions: list[_Mention]


class Proposal(BaseModel, frozen=True):
    """The days worked out from the model's reading, with the words of the question behind each."""

    dates: tuple[date, ...]
    evidence: tuple[str, ...]
    confidence: float


def ask(question: str, today: date, llm: LLM) -> Proposal | None:
    """None when no day is asked about or the words picked do not settle one.

    Raises `DateUnreadable` on a refusal, a cut-off reply, or two replies of the wrong shape.
    """
    reply = _reply(question, llm)

    mentions = [Mention(m.words, m.counted_from) for m in reply.mentions]
    found: dict[date, str] = {}
    for index, mention in enumerate(reply.mentions):
        if mention.role != _ASKED:
            continue
        day = derive(index, mentions, question, today)
        match = quoted(mention.words, question)
        # One unreadable operation day makes the whole reading unusable.
        if day is None or match is None:
            return None
        found.setdefault(day, match[0])
    # A past day set against "aujourd'hui" is a comparison, whatever role the model gave today.
    if len(found) == 1 and min(found) < today and _COMPARING.search(question):
        for mention in reply.mentions:
            match = quoted(mention.words, question)
            if mention.role == _ASKING and match and TODAY.search(fold(match[0])):
                found[today] = match[0]
                break
    if not 1 <= len(found) <= 2:
        return None
    return Proposal(dates=tuple(found), evidence=tuple(found.values()), confidence=_CONFIDENCE)


def _reply(question: str, llm: LLM) -> _Reply:
    for sample in (0, _RETRY_OFFSET):
        response = llm.call(
            LLMRequest(
                model=_MODEL,
                system=_SYSTEM,
                prompt=f"Question: {question}",
                max_tokens=_MAX_TOKENS,
                effort=_EFFORT,
                json_schema=_SCHEMA,
                sample=sample,
                stage="dates",
            )
        )
        if response.stop_reason != "end_turn":
            raise DateUnreadable(f"the date reader stopped: {response.stop_reason}")
        try:
            return _Reply.model_validate_json(response.text)
        except ValidationError:
            continue
    raise DateUnreadable("the date reader gave no readable reply in two tries")
