"""What only the service reads from the environment (`MILLESIME_API_<FIELD>`)."""

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

Mode = Literal["live", "recorded"]

PORT = 8100
# The demo page.
ORIGINS = ("http://localhost:3100", "http://127.0.0.1:3100")


class ApiSettings(BaseModel, frozen=True):
    # Recorded by default: nothing is spent unless someone asks for it.
    mode: Mode = "recorded"
    # Live mode without `reports/shipped.json`, or serving something else than the run it records,
    # serves what nobody has evaluated.
    experimental: bool = False
    # For development: record every prompt and reply in `.local/records.sqlite`. Off, the live
    # server holds them in memory for one question, writes neither, and keeps the model SDK from
    # logging its requests.
    keep_replies: bool = False
    host: str = "127.0.0.1"
    daily_usd: float = Field(default=0.50, ge=0)
    max_question_chars: int = Field(default=1_000, ge=1)
    max_runs: int = Field(default=2, ge=1)
    reports: Path = Path("reports")
    recordings: Path = Path("demo/recorded.json")
    questions: Path = Path("demo/questions.json")

    @classmethod
    def load(cls) -> "ApiSettings":
        found = {
            field: os.environ[variable]
            for field in cls.model_fields
            if (variable := f"MILLESIME_API_{field.upper()}") in os.environ
        }
        return cls.model_validate(found)
