"""The batching wrapper, with a stand-in for the library's model so that no weights load."""

from pathlib import Path

import numpy as np
import pytest

from millesime.index import model
from millesime.index.spec import BGE_M3


def direction(text: str) -> np.ndarray:
    vector = np.zeros(4, dtype=np.float32)
    vector[len(text) % 4] = 1
    return vector


class LengthModel:
    def __init__(self, *args: object, **kwargs: object) -> None:
        pass

    def get_embedding_dimension(self) -> int:
        return 4

    def encode(self, texts: list[str], **kwargs: object) -> np.ndarray:
        return np.stack([direction(text) for text in texts])


def test_vectors_come_back_in_the_order_of_the_texts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(model, "SentenceTransformer", LengthModel)
    embedder = model.SentenceTransformerEmbedder(BGE_M3, tmp_path, device="cpu")
    # Long enough together to be split in several batches, which run longest first.
    texts = ["a" * length for length in (5, 9000, 6, 12003, 7, 9002)]

    vectors = embedder.encode_documents(texts)

    assert embedder.key == BGE_M3.key
    assert np.array_equal(vectors, np.stack([direction(text) for text in texts]))
