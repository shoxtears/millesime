"""Types shared by the systems that answer and the code that scores them."""

from datetime import date
from typing import Literal, Self

from pydantic import BaseModel, model_validator

from millesime.quantities import Unit

Action = Literal["answer", "ask", "refuse"]
Category = Literal["explicit_twin", "implicit_date", "comparison", "refusal", "dateless"]


class Claim(BaseModel, frozen=True):
    """One statement of an answer. `value` and `unit` are kept as written."""

    on: date
    version_id: str
    subject: str
    condition: str
    value: str
    unit: str
    quote: str


class Answer(BaseModel, frozen=True):
    action: Action
    claims: tuple[Claim, ...] = ()
    reason: str = ""

    @model_validator(mode="after")
    def _claims_match_action(self) -> Self:
        if (self.action == "answer") != bool(self.claims):
            raise ValueError("an answer needs at least one claim, the other actions have none")
        return self


class GoldProposition(BaseModel, frozen=True):
    """One fact a correct answer states. The span offsets are into the normalised body text."""

    on: date
    cid: str
    version_id: str
    subject: str
    condition: str
    value: str
    unit: Unit
    span: str
    span_start: int
    span_end: int


class GoldQuestion(BaseModel, frozen=True):
    question_id: str
    prompt: str
    action: Action
    propositions: tuple[GoldProposition, ...]

    @model_validator(mode="after")
    def _propositions_match_action(self) -> Self:
        # An answerable question without a proposition would count any answer as grounded.
        if (self.action == "answer") != bool(self.propositions):
            raise ValueError("gold propositions belong to the action 'answer' only")
        return self


class BenchCase(BaseModel, frozen=True):
    case_id: str
    category: Category
    cid: str | None
    questions: tuple[GoldQuestion, ...]
    notes: dict[str, str]

    @model_validator(mode="after")
    def _shape_matches_category(self) -> Self:
        expected = 2 if self.category == "explicit_twin" else 1
        if len(self.questions) != expected:
            raise ValueError(f"a {self.category} case has {expected} question(s)")
        if len({question.question_id for question in self.questions}) != expected:
            raise ValueError("question ids within a case are distinct")
        if self.category == "comparison" and len(self.questions[0].propositions) != 2:
            raise ValueError("a comparison question has two propositions")
        return self
