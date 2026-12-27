"""Download the upstream benchmark at a pinned commit and verify every file."""

import hashlib
import tempfile
from collections.abc import Callable
from pathlib import Path

import httpx
from pydantic import BaseModel

from millesime.config import Settings
from millesime.data.corpus import CORPUS_PATH, load_questions, load_versions

REPO = "rosecymbler/fiscal-fr-bench"
COMMIT = "6ca3807d46926f6f5b355d2d435b4baa05300bdf"
SUMS_PATH = "data/SHA256SUMS"
# Pins the checksum list itself, so a rewritten upstream list is rejected too.
SUMS_SHA256 = "5dd2ed0322834933ff315dcf49cc0ed21cdf27ff02d1d46aa9e401576117a408"
MANIFEST_NAME = "MANIFEST.json"

Download = Callable[[str, Path], None]


class ChecksumMismatch(Exception):
    def __init__(self, path: str, expected: str, actual: str) -> None:
        super().__init__(f"{path}: expected sha256 {expected}, got {actual}")
        self.path = path
        self.expected = expected
        self.actual = actual


class DatasetManifest(BaseModel):
    repo: str
    commit: str
    files: dict[str, str]
    n_versions: int
    n_articles: int
    n_scored_questions: int


def http_download(url: str, target: Path) -> None:
    with httpx.stream("GET", url, follow_redirects=True, timeout=60) as response:
        response.raise_for_status()
        with target.open("wb") as file:
            for chunk in response.iter_bytes():
                file.write(chunk)


def fetch(
    dest: Path, *, download: Download = http_download, sums_sha256: str = SUMS_SHA256
) -> DatasetManifest:
    """Bring `dest` up to date; files already present with the right hash are kept."""
    base = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}"

    def obtain(path: str, expected: str) -> None:
        _obtain(f"{base}/{path}", dest / path, path, expected, download)

    obtain(SUMS_PATH, sums_sha256)
    listed = _parse_sums((dest / SUMS_PATH).read_text())
    wanted = {
        path: digest
        for path, digest in listed.items()
        if path == CORPUS_PATH or path.startswith("data/benchmark/")
    }
    for path, digest in wanted.items():
        obtain(path, digest)

    versions = load_versions(dest)
    manifest = DatasetManifest(
        repo=REPO,
        commit=COMMIT,
        files={SUMS_PATH: sums_sha256, **wanted},
        n_versions=len(versions),
        n_articles=len({version.cid for version in versions}),
        n_scored_questions=len(load_questions(dest)),
    )
    (dest / MANIFEST_NAME).write_text(manifest.model_dump_json(indent=2) + "\n")
    return manifest


def _parse_sums(text: str) -> dict[str, str]:
    pairs = (line.split(maxsplit=1) for line in text.splitlines() if line.strip())
    return {path: digest for digest, path in pairs}


def _obtain(url: str, target: Path, path: str, expected: str, download: Download) -> None:
    if target.is_file():
        if _sha256(target) == expected:
            return
        target.unlink()
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".part", delete=False) as file:
        partial = Path(file.name)
    try:
        download(url, partial)
        actual = _sha256(partial)
        if actual != expected:
            raise ChecksumMismatch(path, expected, actual)
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main() -> None:
    settings = Settings.load()
    manifest = fetch(settings.data_dir)
    print(f"{manifest.repo}@{manifest.commit}: {len(manifest.files)} files in {settings.data_dir}")
    print(
        f"{manifest.n_versions} versions, {manifest.n_articles} articles, "
        f"{manifest.n_scored_questions} scored questions"
    )


if __name__ == "__main__":
    main()
