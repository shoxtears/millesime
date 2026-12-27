"""What the rest of the code asks for and gets back."""

import hashlib
import json
from typing import Literal

from pydantic import BaseModel, JsonValue


class LLMRequest(BaseModel, frozen=True):
    model: str
    system: str
    prompt: str
    max_tokens: int
    effort: Literal["low", "medium", "high"] = "low"
    json_schema: dict[str, JsonValue] | None = None
    # Distinguishes repeated samples of one prompt.
    sample: int = 0
    # Accounting label. It does not change the answer, so it is not part of the key.
    stage: str

    def key(self) -> str:
        canonical = json.dumps(
            self.model_dump(mode="json", exclude={"stage"}),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return hashlib.sha256(canonical.encode()).hexdigest()


class LLMResponse(BaseModel, frozen=True):
    key: str
    model: str
    text: str
    stop_reason: str
    input_tokens: int
    output_tokens: int
    cost_nanousd: int
    latency_ms: int
    replayed: bool
