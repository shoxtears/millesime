# ruff: noqa: RUF001 -- the dash of French statutory numbering is what is under test.
import hashlib
import json
from collections.abc import Sequence
from datetime import date
from decimal import Decimal

import numpy as np
import pytest

from millesime.data.corpus import RawVersion
from millesime.index.chunker import chunk_article
from millesime.index.embed import embed_missing
from millesime.index.tables import replace_chunks, winning_versions
from millesime.store.ingest import ingest

pytestmark = pytest.mark.db


def raw_version(version_id: str, markup: str, year: int) -> RawVersion:
    return RawVersion(
        version_id=version_id,
        cid="LEGIARTI_A",
        num="39",
        status="VIGUEUR",
        html=markup,
        text="",
        nota="",
        start=date(year, 1, 1),
        end=date(year + 1, 1, 1),
        version_no=Decimal(1),
        code_id="LEGITEXT000006069577",
        section_path="Titre > Chapitre",
    )


SHARED = "<p>I. – " + "partagé " * 300 + "</p>"
VERSIONS = [
    raw_version("V1", SHARED + "<p>II. – " + "ancien " * 300 + "</p>", 2000),
    raw_version("V2", SHARED + "<p>II. – " + "nouveau " * 300 + "</p>", 2001),
]


def vector_of(text: str) -> np.ndarray:
    """A unit vector of its own for every text."""
    seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8])
    vector = np.random.default_rng(seed).standard_normal(1024).astype(np.float32)
    return vector / np.linalg.norm(vector)


class CountingEmbedder:
    key = "test/counting@00000000"

    def __init__(self) -> None:
        self.texts: list[str] = []

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        self.texts += texts
        return np.stack([vector_of(text) for text in texts])

    def encode_query(self, text: str) -> np.ndarray:
        return np.zeros(1024, dtype=np.float32)


def index(connection):
    chunked = {
        version.version_id: chunk_article(version, lambda text: len(text.split()))
        for version in winning_versions(connection)
    }
    replace_chunks(connection, chunked)


def count(connection, table):
    return connection.execute(f"SELECT count(*) FROM {table}").fetchone()[0]


def test_shared_chunk_embedded_once(scratch):
    ingest(scratch, VERSIONS)
    index(scratch)
    embedder = CountingEmbedder()

    first = embed_missing(scratch, embedder)
    second = embed_missing(scratch, embedder)

    assert (count(scratch, "chunk_version"), count(scratch, "chunk")) == (4, 3)
    assert (first, second, len(set(embedder.texts))) == (3, 0, 3)
    assert count(scratch, "chunk_embedding") == 3


def test_rebuilding_keeps_the_vectors_and_drops_chunks_no_version_uses(scratch):
    ingest(scratch, VERSIONS)
    index(scratch)
    embed_missing(scratch, CountingEmbedder())

    ingest(scratch, VERSIONS[:1])
    index(scratch)
    embedder = CountingEmbedder()

    assert embed_missing(scratch, embedder) == 0
    assert (count(scratch, "chunk"), count(scratch, "chunk_embedding")) == (2, 2)


class InterruptedEmbedder(CountingEmbedder):
    """Stops on the second batch, as a killed run would."""

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        if self.texts:
            raise KeyboardInterrupt
        return super().encode_documents(texts)


def test_each_vector_is_stored_with_its_own_text_across_an_interrupted_run(scratch):
    # Stored in another order than by length, which is the order they are embedded in.
    for number, length in enumerate([3, 9, 1, 7, 5]):
        scratch.execute(
            "INSERT INTO chunk (hash, prefix, body) VALUES (%s, 'p', %s)",
            [bytes([number]), "mot " * length],
        )
    with pytest.raises(KeyboardInterrupt):
        embed_missing(scratch, InterruptedEmbedder(), commit_every=2)
    resumed = CountingEmbedder()

    assert embed_missing(scratch, resumed, commit_every=2) == 3
    stored = scratch.execute(
        "SELECT c.content, e.embedding::text, e.model FROM chunk c "
        "JOIN chunk_embedding e USING (hash)"
    ).fetchall()
    assert len(stored) == 5
    for content, embedding, model in stored:
        # halfvec keeps about three digits.
        assert np.allclose(json.loads(embedding), vector_of(content), atol=1e-3)
        assert model == resumed.key


@pytest.mark.parametrize("query", ["foncière", "fonciere", "l'impot"])
def test_bm25_finds_french_words_typed_with_or_without_accents(scratch, query):
    ingest(scratch, [raw_version("V1", "<p>L'impôt sur la propriété foncière.</p>", 2000)])
    index(scratch)

    found = scratch.execute(
        "SELECT count(*) FROM chunk "
        "WHERE content ||| %(q)s OR content::pdb.alias('content_folded') ||| %(q)s",
        {"q": query},
    ).fetchone()

    assert found == (1,)
