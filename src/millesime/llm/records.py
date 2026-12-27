"""Recorded replies: a local SQLite file plus the committed, read-only packs."""

import gzip
import json
from collections.abc import Collection
from functools import cached_property
from pathlib import Path

from pydantic import BaseModel, JsonValue

from millesime.llm.sqlite import connect, create_database


class Recording(BaseModel, frozen=True):
    key: str
    # The request without its stage, so that a pack can be audited on its own.
    request: dict[str, JsonValue]
    text: str
    stop_reason: str
    input_tokens: int
    output_tokens: int
    cost_nanousd: int
    latency_ms: int


_SCHEMA = "CREATE TABLE IF NOT EXISTS recordings (key TEXT PRIMARY KEY, body TEXT NOT NULL)"


class RecordStore:
    def __init__(self, local: Path, packs: Path | None) -> None:
        self._local = local
        self._packs = packs
        create_database(local, _SCHEMA)

    def get(self, key: str) -> Recording | None:
        with connect(self._local) as db:
            row = db.execute("SELECT body FROM recordings WHERE key = ?", (key,)).fetchone()
        if row is not None:
            return Recording.model_validate_json(row[0])
        return self._packed.get(key)

    def put(self, recording: Recording) -> None:
        with connect(self._local) as db:
            db.execute(
                "INSERT OR REPLACE INTO recordings VALUES (?, ?)",
                (recording.key, recording.model_dump_json()),
            )

    def export_pack(self, name: str, keys: Collection[str]) -> Path:
        """Write `name`.jsonl.gz; the same recordings always give the same bytes."""
        if self._packs is None:
            raise ValueError("this store has no pack directory")
        lines: list[str] = []
        for key in sorted(set(keys)):
            recording = self.get(key)
            if recording is None:
                raise KeyError(key)
            lines.append(
                json.dumps(recording.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)
            )
        self._packs.mkdir(parents=True, exist_ok=True)
        path = self._packs / f"{name}.jsonl.gz"
        partial = path.with_name(f"{path.name}.part")
        partial.write_bytes(gzip.compress("".join(f"{line}\n" for line in lines).encode(), mtime=0))
        partial.replace(path)
        self.__dict__.pop("_packed", None)
        return path

    @cached_property
    def _packed(self) -> dict[str, Recording]:
        packed: dict[str, Recording] = {}
        for path in sorted(self._packs.glob("*.jsonl.gz")) if self._packs else []:
            # split("\n"), not splitlines(): reply text may contain U+2028.
            for line in gzip.decompress(path.read_bytes()).decode().split("\n"):
                if line:
                    recording = Recording.model_validate_json(line)
                    packed[recording.key] = recording
        return packed
