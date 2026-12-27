"""The system a reader compares with: it knows only the text in force today."""

from datetime import date

from millesime.agent.common import DEPTH, MODEL, PASSAGES, Articles, hit_refs, versions_in
from millesime.agent.outcome import Outcome
from millesime.agent.trace import Trace
from millesime.answer.answerer import draft
from millesime.answer.context import passages
from millesime.dates.models import AsOf
from millesime.llm import LLM
from millesime.retrieval.hits import Retriever


class CurrentText:
    """One search and one answer, as of today whatever date the question names."""

    name = "current_text"

    def __init__(
        self, retriever: Retriever, store: Articles, llm: LLM, *, today: date, model: str = MODEL
    ) -> None:
        self._retriever = retriever
        self._store = store
        self._llm = llm
        self._today = today
        self._model = model

    def run(self, question: str, *, sample: int = 0) -> Outcome:
        trace = Trace(self._llm)
        today = self._today
        as_of = AsOf(kind="point", dates=(today,), evidence=(), confidence=1.0, source="parser")
        with trace.step("search") as note:
            ranked = {today: self._retriever.search(question, today, DEPTH)}
            note.summary = "searched the current text only"
        with trace.step("answer") as note:
            shown = passages(ranked, PASSAGES, store=self._store)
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
