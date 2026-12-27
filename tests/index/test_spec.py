from pathlib import Path

import pytest

from millesime.index.spec import BGE_M3, QWEN3, EmbedderSpec


def test_the_key_names_the_revision() -> None:
    assert BGE_M3.key == "BAAI/bge-m3@5617a9f6"
    assert QWEN3.key == "Qwen/Qwen3-Embedding-0.6B@97b0c614"


def model_directory(root: Path, weights: bytes, config: str) -> EmbedderSpec:
    directory = root / "tuned"
    (directory / "1_Pooling").mkdir(parents=True, exist_ok=True)
    (directory / "model.safetensors").write_bytes(weights)
    (directory / "1_Pooling" / "config.json").write_text(config)
    return EmbedderSpec(name=str(directory), revision=None)


def test_a_local_model_is_keyed_by_its_weights_and_configuration(tmp_path: Path) -> None:
    first = model_directory(tmp_path, b"one", "{}").key

    assert first.startswith("tuned@")
    assert len(first) == len("tuned@") + 8
    assert model_directory(tmp_path, b"one", "{}").key == first
    assert model_directory(tmp_path, b"two", "{}").key != first
    assert model_directory(tmp_path, b"one", '{"mean": true}').key != first


def test_files_that_do_not_shape_vectors_leave_the_key_alone(tmp_path: Path) -> None:
    spec = model_directory(tmp_path, b"one", "{}")
    before = spec.key
    (tmp_path / "tuned" / "README.md").write_text("notes")
    (tmp_path / "tuned" / "checkpoint-10").mkdir()
    (tmp_path / "tuned" / "checkpoint-10" / "model.safetensors").write_bytes(b"older")

    assert spec.key == before


def test_a_directory_without_weights_has_no_key(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no model weights"):
        _ = EmbedderSpec(name=str(tmp_path), revision=None).key
