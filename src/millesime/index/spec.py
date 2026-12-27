"""The two candidate embedding models: pinned revisions and how each expects its input.

Kept apart from the model code so that whatever formats a query or a document, including the
fine-tuned model later, reads it from here.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal


@dataclass(frozen=True, slots=True)
class EmbedderSpec:
    name: str
    revision: str | None
    """Hugging Face commit; None for a model kept in a local directory."""
    query_template: str = "{text}"
    document_template: str = "{text}"
    padding_side: Literal["left", "right"] = "right"

    def format_query(self, text: str) -> str:
        return self.query_template.format(text=text)

    def format_document(self, text: str) -> str:
        return self.document_template.format(text=text)


DIMENSIONS = 1024

# Qwen3: one-sentence instruction on queries only, last-token pooling, hence left padding.
# The wording is the model's own "query" prompt. bge-m3 takes both sides as they are.
QWEN3 = EmbedderSpec(
    name="Qwen/Qwen3-Embedding-0.6B",
    revision="97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
    query_template=(
        "Instruct: Given a web search query, retrieve relevant passages that answer the query\n"
        "Query:{text}"
    ),
    padding_side="left",
)
BGE_M3 = EmbedderSpec(name="BAAI/bge-m3", revision="5617a9f61b028005a4858fdac845db406aefb181")

SPECS = {spec.name: spec for spec in (QWEN3, BGE_M3)}


def model_cache(local_dir: Path) -> Path:
    return local_dir / "hf"
