"""Run a sentence-transformers model: the only module that touches it and torch."""

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from millesime.index.spec import EmbedderSpec, model_cache

Device = Literal["cpu", "mps"]

# Padded tokens per batch, estimated at three characters a token. Keeps the memory of a batch
# flat whatever the length of its texts.
_BATCH_TOKENS = 8192
_MAX_BATCH = 64


class SentenceTransformerEmbedder:
    """Normalised float32 vectors, computed in float16 on the Mac GPU when there is one."""

    def __init__(self, spec: EmbedderSpec, local_dir: Path, device: Device | None = None) -> None:
        self.name = spec.name
        self.spec = spec
        self.device: Device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self._model = SentenceTransformer(
            spec.name,
            revision=spec.revision,
            cache_folder=str(model_cache(local_dir)),
            device=self.device,
            model_kwargs={"dtype": torch.float16 if self.device == "mps" else torch.float32},
            processor_kwargs={"padding_side": spec.padding_side},
        )

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        formatted = [self.spec.format_document(text) for text in texts]
        order = sorted(range(len(formatted)), key=lambda i: -len(formatted[i]))
        vectors = np.zeros((len(texts), self._dimensions()), dtype=np.float32)
        for batch in _batches(order, formatted):
            vectors[batch] = self._encode([formatted[i] for i in batch])
        if self.device == "mps":
            torch.mps.empty_cache()
        return vectors

    def encode_query(self, text: str) -> np.ndarray:
        return self._encode([self.spec.format_query(text)])[0]

    def _dimensions(self) -> int:
        dimensions = self._model.get_embedding_dimension()
        if dimensions is None:
            raise ValueError(f"{self.name} does not say how long its vectors are")
        return dimensions

    def _encode(self, texts: list[str]) -> np.ndarray:
        # The spec has already formatted the text: no prompt from the model's own configuration.
        vectors = self._model.encode(  # pyright: ignore[reportUnknownMemberType]
            texts,
            prompt="",
            batch_size=len(texts),
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        # Normalised again in float32: float16 leaves the lengths off in the fourth digit.
        full = np.asarray(vectors, dtype=np.float32)
        return full / np.linalg.norm(full, axis=1, keepdims=True)


def _batches(longest_first: list[int], texts: Sequence[str]) -> Iterator[list[int]]:
    start = 0
    while start < len(longest_first):
        width = len(texts[longest_first[start]]) // 3 + 1
        size = max(1, min(_MAX_BATCH, _BATCH_TOKENS // width))
        yield longest_first[start : start + size]
        start += size
