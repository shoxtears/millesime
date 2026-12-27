"""Count tokens with the tokenizers of both candidate models, so that either can read a chunk."""

from pathlib import Path

from huggingface_hub import hf_hub_download  # pyright: ignore[reportUnknownVariableType]
from tokenizers import Tokenizer

from millesime.index.chunker import CountTokens
from millesime.index.spec import SPECS, EmbedderSpec, model_cache


def load_token_counter(local_dir: Path) -> CountTokens:
    """The larger of the two counts, special tokens included."""
    tokenizers = [_load(spec, local_dir) for spec in SPECS.values()]

    def count(text: str) -> int:
        return max(len(tokenizer.encode(text).ids) for tokenizer in tokenizers)

    return count


def _load(spec: EmbedderSpec, local_dir: Path) -> Tokenizer:
    path = hf_hub_download(
        spec.name, "tokenizer.json", revision=spec.revision, cache_dir=model_cache(local_dir)
    )
    tokenizer = Tokenizer.from_file(path)
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer
