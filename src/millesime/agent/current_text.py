"""Ordinary RAG: the systems that search only the text in force today, whatever date is asked.

`CurrentText` is what a reader compares with, in the demo and in the exploratory comparison.
`CurrentTextTold` is its strongest fair form: the model reads which days are asked and on which
of them each passage applies, so it can see that the text is not of the right day.
"""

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
from millesime.agent.outcome import Outcome
from millesime.agent.trace import Trace
from millesime.answer.answerer import draft
from millesime.answer.context import passages
from millesime.dates import DateUnreadable
from millesime.dates.models import AsOf
from millesime.llm import LLM
from millesime.retrieval.hits import Retriever

# Added to the dated prompt, which would else not say what was searched. It is part of the
# configuration of the arm: `agent.evaluate` hashes it.
TEXTS_OF = (
    "Les passages ci-dessus sont les textes en vigueur le {today}, quelle que soit la date "
    "demandée."
)


class CurrentText:
    """One search and one answer, as of today whatever date the question names."""

    name = "current_text"

    def __init__(
        self,
        retriever: Retriever,
        store: Articles,
        llm: LLM,
        *,
        today: date,
        model: str = MODEL,
        limit: int = PASSAGES,
    ) -> None:
        self._retriever = retriever
        self._store = store
        self._llm = llm
        self._today = today
        self._model = model
        self._limit = limit

    def run(self, question: str, *, sample: int = 0) -> Outcome:
        trace = Trace(self._llm)
        today = self._today
        as_of = AsOf(kind="point", dates=(today,), evidence=(), confidence=1.0, source="parser")
        with trace.step("search") as note:
            ranked = {today: self._retriever.search(question, today, DEPTH)}
            note.summary = "searched the current text only"
        with trace.step("answer") as note:
            shown = passages(ranked, self._limit, store=self._store)
            # An index over today's code holds no validity dates, and its model is told none.
            drafted = draft(
                question, as_of, shown, trace.llm, model=self._model, sample=sample, dated=False
            )
            note.summary = drafted.failure or (drafted.answer.action if drafted.answer else "")
        return trace.outcome(
            question,
            as_of,
            drafted.answer,
            stopped_by=None if drafted.failure else "done",
            hits=hit_refs(shown, ranked, versions_in(ranked)),
        )


class CurrentTextTold:
    """The same search, answered with the dated prompt: the dates asked are the question's."""

    name = "current_text_told"

    def __init__(
        self,
        retriever: Retriever,
        store: Articles,
        llm: LLM,
        *,
        today: date,
        model: str = MODEL,
        limit: int = PASSAGES,
    ) -> None:
        self._retriever = retriever
        self._store = store
        self._llm = llm
        self._today = today
        self._model = model
        self._limit = limit

    def run(self, question: str, *, sample: int = 0) -> Outcome:
        trace = Trace(self._llm)
        today = self._today
        try:
            as_of = resolve_date(question, today, trace)
        except DateUnreadable:
            return trace.unread_date(question)
        searched = {}
        asked = {}
        if as_of.kind in ("point", "compare"):
            with trace.step("search") as note:
                searched = {today: self._retriever.search(question, today, DEPTH)}
                # Each passage is marked with the asked dates on which its version applies.
                asked = dict.fromkeys(as_of.dates, searched[today])
                note.summary = "searched the current text only"
                note.detail = {"query": question, "found": found_detail(searched)}
        with trace.step("answer") as note:
            shown = passages(asked, self._limit, store=self._store)
            drafted = draft(
                question,
                as_of,
                shown,
                trace.llm,
                model=self._model,
                sample=sample,
                note=TEXTS_OF.format(today=today.isoformat()),
            )
            note.summary = drafted.failure or (drafted.answer.action if drafted.answer else "")
            note.detail = {"passages": passage_detail(shown)}
        return trace.outcome(
            question,
            as_of,
            drafted.answer,
            stopped_by=None if drafted.failure else "done",
            hits=hit_refs(shown, searched, versions_in(searched)),
        )
