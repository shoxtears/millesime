"""Settings shared by every command, read from the environment."""

import os
from datetime import date
from pathlib import Path

from pydantic import BaseModel


class Settings(BaseModel, frozen=True):
    data_dir: Path = Path("data/raw")
    local_dir: Path = Path(".local")
    recordings_dir: Path = Path("recordings")
    database_url: str = "postgresql://millesime:millesime@127.0.0.1:5441/millesime"
    test_database_url: str = "postgresql://millesime:millesime@127.0.0.1:5441/millesime_test"
    env_file: Path = Path(".env")
    # The benchmark's "today": its gold answers to questions about current law were established
    # on this date. Reading the wall clock would change the expected version as the law changes.
    today: date = date(2026, 8, 5)

    @classmethod
    def load(cls) -> "Settings":
        overrides = {
            field: os.environ[variable]
            for field, variable in _VARIABLES.items()
            if variable in os.environ
        }
        return cls.model_validate(overrides)


_VARIABLES = {
    field: f"MILLESIME_{field.upper()}"
    for field in (
        "data_dir",
        "local_dir",
        "recordings_dir",
        "database_url",
        "test_database_url",
        "env_file",
    )
}
