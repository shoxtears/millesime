"""One search with the question as it is, one answer, nothing checked afterwards."""

from datetime import date

from millesime.agent.common import (
    DEPTH,
    MODEL,
    PASSAGES,
    Articles,
    found_detail,
    hit_refs,
    passage_detail,
    resolve_date,
    versions_in,
)
from millesime.agent.outcome import Outcome, System
from millesime.agent.trace import Trace
from millesime.answer.answerer import draft
from millesime.answer.context import passages
from millesime.config import Settings
from millesime.dates import DateUnreadable
from millesime.llm import LLM
from millesime.retrieval.hits import Retriever


class SinglePass:
    name = "single_pass"

    def __init__(
        self,
        retriever: Retriever,
        store: Articles,
        llm: LLM,
        *,
        model: str,
        today: date,
        limit: int,
        depth: int,
    ) -> None:
        self._retriever = retriever
        self._store = store
        self._llm = llm
        self._model = model
        self._today = today
        self._limit = limit
        self._depth = depth

    def run(self, question: str, *, sample: int = 0) -> Outcome:
        trace = Trace(self._llm)
        try:
            as_of = resolve_date(question, self._today, trace)
        except DateUnreadable:
            return trace.unread_date(question)
        ranked = {}
        if as_of.kind in ("point", "compare"):
            with trace.step("search") as note:
                ranked = {
                    on: self._retriever.search(question, on, self._depth) for on in as_of.dates
                }
                note.summary = f"searched the question on {len(ranked)} date(s)"
                note.detail = {"query": question, "found": found_detail(ranked)}
        with trace.step("answer") as note:
            shown = passages(ranked, self._limit, store=self._store)
            drafted = draft(question, as_of, shown, trace.llm, model=self._model, sample=sample)
            note.summary = drafted.failure or (drafted.answer.action if drafted.answer else "")
            note.detail = {"passages": passage_detail(shown)}
        return trace.outcome(
            question,
            as_of,
            drafted.answer,
            stopped_by=None if drafted.failure else "done",
            hits=hit_refs(shown, ranked, versions_in(ranked)),
        )


def single_pass(
    retriever: Retriever,
    store: Articles,
    llm: LLM,
    *,
    model: str = MODEL,
    today: date | None = None,
    passages: int = PASSAGES,
    depth: int = DEPTH,
) -> System:
    today = today or Settings.load().today
    return SinglePass(retriever, store, llm, model=model, today=today, limit=passages, depth=depth)
