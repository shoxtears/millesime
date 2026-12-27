"""Settings shared by every command, read from the environment."""

import os
from datetime import date
from pathlib import Path

from pydantic import BaseModel, Field, field_validator


class Settings(BaseModel, frozen=True):
    data_dir: Path = Field(default=Path("data/raw"), validate_default=True)
    local_dir: Path = Field(default=Path(".local"), validate_default=True)
    recordings_dir: Path = Path("recordings")
    database_url: str = "postgresql://millesime:millesime@127.0.0.1:5441/millesime"
    test_database_url: str = "postgresql://millesime:millesime@127.0.0.1:5441/millesime_test"
    env_file: Path = Path(".env")
    # The benchmark's "today": its gold answers to questions about current law were established
    # on this date. Reading the wall clock would change the expected version as the law changes.
    today: date = date(2026, 8, 5)

    @field_validator("data_dir", "local_dir")
    @classmethod
    def _inside_the_repository(cls, folder: Path) -> Path:
        # Relative to the current directory, a run from elsewhere would start a new spend
        # ledger and so get a new budget.
        return folder if folder.is_absolute() else _repository_root() / folder

    @classmethod
    def load(cls) -> "Settings":
        overrides = {
            field: os.environ[variable]
            for field, variable in _VARIABLES.items()
            if variable in os.environ
        }
        return cls.model_validate(overrides)


def _repository_root() -> Path:
    for folder in Path(__file__).resolve().parents:
        if (folder / "pyproject.toml").is_file():
            return folder
    raise FileNotFoundError("no pyproject.toml above the package: set absolute folders")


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
