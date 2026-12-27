"""The cross-encoder: the only module of retrieval that touches it and torch."""

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from millesime.index.spec import model_cache

RERANKER = "BAAI/bge-reranker-v2-m3"
REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
# Chunks hold at most 512 tokens; the rest is room for the question, so no passage is cut.
_MAX_TOKENS = 1024
_BATCH = 8


class Reranker(Protocol):
    key: str
    """Model and revision: stored results are kept under it."""

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """The probability, one per passage, that it answers the query."""
        ...


class CrossEncoderReranker:
    """float16 on the Mac GPU when there is one."""

    key = f"{RERANKER}@{REVISION[:8]}"

    def __init__(self, local_dir: Path) -> None:
        # Imported here: torch takes seconds, and only one arm needs it.
        import torch
        from sentence_transformers import CrossEncoder

        self._sigmoid = torch.nn.Sigmoid()
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        self._model = CrossEncoder(
            RERANKER,
            revision=REVISION,
            cache_folder=str(model_cache(local_dir)),
            device=device,
            max_length=_MAX_TOKENS,
            model_kwargs={"dtype": torch.float16 if device == "mps" else torch.float32},
        )

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        scores = self._model.predict(  # pyright: ignore[reportUnknownMemberType]
            [(query, passage) for passage in passages],
            batch_size=_BATCH,
            activation_fn=self._sigmoid,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return [float(score) for score in scores]
