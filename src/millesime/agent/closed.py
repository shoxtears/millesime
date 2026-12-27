"""No retrieval: the model answers from memory and code finds the version it points at."""

from datetime import date

from pydantic import BaseModel

from millesime.agent.calls import ask_json
from millesime.agent.common import MODEL, Articles, resolve_date
from millesime.agent.lookup import clean_number, find
from millesime.agent.outcome import Outcome, System
from millesime.agent.prompts import closed_book as prompt
from millesime.agent.trace import Trace
from millesime.answer.answerer import MAX_TOKENS, draft
from millesime.config import Settings
from millesime.data.corpus import CODE_NAMES
from millesime.dates import AsOf, DateUnreadable
from millesime.llm import LLM
from millesime.schema import Action, Answer, Claim

_CODE_IDS = {name: code_id for code_id, name in CODE_NAMES.items()}


class _Claim(BaseModel):
    code: str
    article: str
    on: date
    subject: str
    condition: str
    value: str
    unit: str
    quote: str


class _Reply(BaseModel):
    action: Action
    claims: list[_Claim]
    reason: str


class ClosedBook:
    name = "closed_book"

    def __init__(self, store: Articles, llm: LLM, *, model: str, today: date) -> None:
        self._store = store
        self._llm = llm
        self._model = model
        self._today = today

    def run(self, question: str, *, sample: int = 0) -> Outcome:
        trace = Trace(self._llm)
        try:
            as_of = resolve_date(question, self._today, trace)
        except DateUnreadable:
            return trace.unread_date(question)
        with trace.step("answer") as note:
            answer = self._answer(question, as_of, sample, trace)
            note.summary = answer.action if answer else "no usable reply"
        return trace.outcome(question, as_of, answer, stopped_by="done" if answer else None)

    def _answer(self, question: str, as_of: AsOf, sample: int, trace: Trace) -> Answer | None:
        if as_of.kind in ("missing", "future"):
            # The answerer's fixed replies, without a call.
            return draft(question, as_of, (), trace.llm, model=self._model).answer

        def parse(text: str) -> Answer:
            reply = _Reply.model_validate_json(text)
            if any(claim.on not in as_of.dates for claim in reply.claims):
                raise ValueError("a claim is for a date that was not asked")
            claims = tuple(self._claim(claim) for claim in reply.claims)
            return Answer(action=reply.action, claims=claims, reason=reply.reason)

        return ask_json(
            trace.llm,
            parse,
            model=self._model,
            system=prompt.SYSTEM,
            prompt=prompt.user_prompt(question, as_of.dates),
            schema=prompt.SCHEMA,
            max_tokens=MAX_TOKENS,
            sample=sample,
            stage="closed_book",
        )

    def _claim(self, claim: _Claim) -> Claim:
        number = clean_number(claim.article)
        found = find(self._store, number, claim.on, _CODE_IDS.get(claim.code))
        # An article that does not exist on the date stays in the answer, as an error of it.
        version_id = found[0].version_id if found else f"unresolved:{claim.code} {number}"
        fields = claim.model_dump(exclude={"code", "article"})
        return Claim(version_id=version_id, **fields)


def closed_book(
    store: Articles, llm: LLM, *, model: str = MODEL, today: date | None = None
) -> System:
    return ClosedBook(store, llm, model=model, today=today or Settings.load().today)
