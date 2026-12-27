import hashlib
from pathlib import Path

import pytest

from millesime.config import Settings
from millesime.data.fetch import COMMIT, REPO, ChecksumMismatch, fetch

PARQUET = "data/articles_cgi_versioned.parquet"
BASE = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/"


def fake_download(contents: dict[str, bytes]):
    def download(url: str, target: Path) -> None:
        target.write_bytes(contents[url.removeprefix(BASE)])

    return download


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def test_fetch_rejects_wrong_checksum(tmp_path: Path):
    sums = f"{sha256(b'expected')}  {PARQUET}\n".encode()
    download = fake_download({"data/SHA256SUMS": sums, PARQUET: b"tampered"})

    with pytest.raises(ChecksumMismatch) as error:
        fetch(tmp_path, download=download, sums_sha256=sha256(sums))

    assert error.value.expected == sha256(b"expected")
    assert error.value.actual == sha256(b"tampered")
    assert [path.name for path in (tmp_path / "data").iterdir()] == ["SHA256SUMS"]


def test_fetch_rejects_changed_checksum_file(tmp_path: Path):
    download = fake_download({"data/SHA256SUMS": b"edited upstream"})

    with pytest.raises(ChecksumMismatch):
        fetch(tmp_path, download=download)

    assert list((tmp_path / "data").iterdir()) == []


@pytest.mark.corpus
def test_manifest_counts():
    def no_download(url: str, target: Path) -> None:
        raise AssertionError(f"data/raw is incomplete or altered: {url}")

    manifest = fetch(Settings.load().data_dir, download=no_download)

    assert manifest.n_versions == 32_436
    assert manifest.n_articles == 8_076
    assert manifest.n_scored_questions == 209
