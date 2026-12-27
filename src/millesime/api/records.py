"""What the live server holds of a question and its replies: in memory, for that question only.

A question can hold somebody's income or family situation, so nothing of it is written unless
`MILLESIME_API_KEEP_REPLIES` asks for it.
"""

from pathlib import Path

from millesime.llm import Recording, RecordStore


class Packs(RecordStore):
    """The committed recordings, read only; no local file is opened or created."""

    def __init__(self, directory: Path) -> None:
        self._packs = directory

    def get(self, key: str) -> Recording | None:
        return self._packed.get(key)


class QuestionRecords(RecordStore):
    """The store of one question. Its two samples must share the reading of the date, as the
    gate was calibrated, and a second reading would be paid again."""

    def __init__(self, packs: Packs) -> None:
        self._shared = packs
        self._replies: dict[str, Recording] = {}

    def get(self, key: str) -> Recording | None:
        return self._replies.get(key) or self._shared.get(key)

    def put(self, recording: Recording) -> None:
        self._replies[recording.key] = recording
