from pathlib import Path

import pytest

from millesime.config import Settings

ROOT = Path(__file__).parents[1]


def test_relative_folders_belong_to_the_repository_wherever_the_command_runs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MILLESIME_DATA_DIR", raising=False)
    monkeypatch.setenv("MILLESIME_LOCAL_DIR", "elsewhere/ledger")

    settings = Settings.load()

    assert settings.data_dir == ROOT / "data" / "raw"
    assert settings.local_dir == ROOT / "elsewhere" / "ledger"
    assert Settings().local_dir == ROOT / ".local"


def test_an_absolute_folder_from_the_environment_is_kept(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MILLESIME_LOCAL_DIR", str(tmp_path))

    assert Settings.load().local_dir == tmp_path
