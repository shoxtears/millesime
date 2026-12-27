"""Results of the arms kept on disk, each with the time its first computation took.

The reranker takes seconds a query, and the evaluations ask the same queries again. Only ids,
hashes and scores are stored; the text is read back from the store. The key holds everything
a result depends on, so a changed component cannot return an old one. Off for the API.

A run must not report the time of a cache hit: `time_owed` is what a measurement around
`search` has to add to get the recorded time back.
"""

import hashlib
import json
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from psycopg.rows import class_row
from pydantic import BaseModel, TypeAdapter

from millesime.index.embed import Embedder
from millesime.index.spec import SPECS, EmbedderSpec
from millesime.llm.sqlite import connect, create_database
from millesime.retrieval.arms import build
from millesime.retrieval.candidates import Connection, require_vectors, vector_digest
from millesime.retrieval.hits import DateRange, Hit, Retriever
from millesime.retrieval.rerank import CrossEncoderReranker, Reranker

_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS results (key TEXT PRIMARY KEY, seconds REAL NOT NULL, "
    "hits TEXT NOT NULL);"
)
# The code that decides what a search returns, the embedding of queries and documents included.
SOURCES = tuple(
    Path(__file__).parent / name
    for name in (
        "arms.py",
        "candidates.py",
        "fusion.py",
        "hits.py",
        "lookup.py",
        "rerank.py",
        "../index/spec.py",
        "../index/model.py",
    )
)
_thread = threading.local()


class _Stored(BaseModel, frozen=True):
    cid: str
    version_id: str
    chunk_hash: str
    score: float
    valid_from: date


_HITS = TypeAdapter(list[_Stored])


def time_owed() -> float:
    """Seconds, summed over this thread: recorded time of its searches minus the time they took."""
    return getattr(_thread, "owed", 0.0)


class CachedRetriever:
    """An arm behind the cache. Look-ups run in parallel; computing is one search at a time."""

    def __init__(
        self,
        retriever: Retriever,
        conn: Connection,
        path: Path,
        *,
        identity: Sequence[str | None],
        fixed_date: date | None = None,
        refresh: bool = False,
    ) -> None:
        """`identity` names the models; `fixed_date` is the date of an arm that ignores `as_of`.

        With `refresh`, each result is computed again the first time this object is asked.
        """
        self.name = retriever.name
        self.requires_date = retriever.requires_date
        self._retriever = retriever
        self._conn = conn
        self._path = path
        self._identity = [self.name, *identity, _corpus_digest(conn), _code_digest()]
        self._fixed_date = fixed_date
        self._refresh = refresh
        self._refreshed: set[str] = set()
        self._lock = threading.Lock()
        create_database(path, _SCHEMA)

    def search(self, query: str, as_of: date | None, k: int) -> list[Hit]:
        started = time.perf_counter()
        hits, seconds = self.timed(query, as_of, k)
        _thread.owed = time_owed() + seconds - (time.perf_counter() - started)
        return hits

    def timed(self, query: str, as_of: date | None, k: int) -> tuple[list[Hit], float]:
        """The hits and the seconds their first computation took."""
        key = self._key(query, as_of, k)
        found = self._lookup(key)
        if found is None:
            with self._lock:
                # Another thread may have computed it while this one waited.
                found = self._lookup(key)
                if found is None:
                    return self._compute(key, query, as_of, k)
        return found

    def warm_up(self, queries: Sequence[tuple[str, date]], k: int) -> None:
        """Searches that are neither stored nor timed, so that the first stored time is warm."""
        with self._lock:
            for query, on in queries:
                self._retriever.search(query, on, k)

    def _compute(self, key: str, query: str, as_of: date | None, k: int) -> tuple[list[Hit], float]:
        started = time.perf_counter()
        hits = self._retriever.search(query, as_of, k)
        seconds = time.perf_counter() - started
        stored = [
            _Stored(
                cid=hit.cid,
                version_id=hit.version_id,
                chunk_hash=hit.chunk_hash.hex(),
                score=hit.score,
                valid_from=hit.valid.start,
            )
            for hit in hits
        ]
        with connect(self._path) as db:
            db.execute(
                "INSERT OR REPLACE INTO results VALUES (?, ?, ?)",
                (key, seconds, _HITS.dump_json(stored).decode()),
            )
        self._refreshed.add(key)
        return hits, seconds

    def _lookup(self, key: str) -> tuple[list[Hit], float] | None:
        if self._refresh and key not in self._refreshed:
            return None
        with connect(self._path) as db:
            row = db.execute("SELECT seconds, hits FROM results WHERE key = ?", (key,)).fetchone()
        if row is None:
            return None
        return _read_back(self._conn, _HITS.validate_json(row[1])), float(row[0])

    def _key(self, query: str, as_of: date | None, k: int) -> str:
        on = self._fixed_date or (as_of if self.requires_date else None)
        # A dated arm without a date is not stored: the arm itself refuses it.
        missing = self.requires_date and as_of is None
        parts = [*self._identity, query, on.isoformat() if on else None, k, missing]
        return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def cached(
    name: str,
    conn: Connection,
    *,
    path: Path,
    embedder: Embedder | None,
    reranker: Reranker | None = None,
    today: date,
    local_dir: Path | None = None,
    refresh: bool = False,
    vector_digests: dict[str, str] | None = None,
) -> CachedRetriever:
    """The arm `name` as `build` makes it, behind the cache at `path`.

    Refuses an embedder that lacks vectors. A process that builds several arms passes the same
    `vector_digests`, so that the vectors of a model are read once.
    """
    models: list[str | None] = [None, None]
    if embedder is not None and name not in ("regex-lookup", "bm25"):
        if name.endswith("+tuned") and embedder.key in {spec.key for spec in SPECS.values()}:
            raise ValueError(f"the arm {name!r} needs a local model directory, not {embedder.key}")
        require_vectors(conn, embedder.key, embedder.key.rsplit("@", 1)[0])
        digests = {} if vector_digests is None else vector_digests
        if embedder.key not in digests:
            digests[embedder.key] = vector_digest(conn, embedder.key)
        models = [embedder.key, digests[embedder.key], *_templates(embedder)]
    if "rerank" in name and reranker is None:
        if local_dir is None:
            raise ValueError(f"the arm {name!r} needs a reranker or the folder to load it from")
        reranker = CrossEncoderReranker(local_dir)
    retriever = build(name, conn, embedder=embedder, reranker=reranker, today=today)
    return CachedRetriever(
        retriever,
        conn,
        path,
        identity=(*models, reranker.key if "rerank" in name and reranker else None),
        fixed_date=today if name == "static-dense" else None,
        refresh=refresh,
    )


def _templates(embedder: Embedder) -> list[str]:
    """How the model is fed, when it says: a test double may not."""
    spec: object = getattr(embedder, "spec", None)
    if not isinstance(spec, EmbedderSpec):
        return []
    return [spec.query_template, spec.document_template, spec.padding_side]


@dataclass(frozen=True, slots=True)
class _Text:
    version_id: str
    chunk_hash: bytes
    num: str
    code_id: str
    prefix: str
    body: str
    valid_from: date
    valid_to: date | None


def _read_back(conn: Connection, stored: Sequence[_Stored]) -> list[Hit]:
    with conn.cursor(row_factory=class_row(_Text)) as cursor:
        rows = cursor.execute(
            "SELECT v.version_id, c.hash AS chunk_hash, v.num, v.code_id, c.prefix, c.body, "
            "lower(i.valid) AS valid_from, upper(i.valid) AS valid_to "
            "FROM unnest(%s::text[], %s::bytea[], %s::date[]) AS wanted (version_id, hash, start) "
            "JOIN article_version v ON v.version_id = wanted.version_id "
            "JOIN version_interval i ON i.version_id = wanted.version_id "
            "AND lower(i.valid) = wanted.start "
            "JOIN chunk c ON c.hash = wanted.hash",
            [
                [s.version_id for s in stored],
                [bytes.fromhex(s.chunk_hash) for s in stored],
                [s.valid_from for s in stored],
            ],
        ).fetchall()
    texts = {(row.version_id, row.chunk_hash.hex()): row for row in rows}
    hits: list[Hit] = []
    for item in stored:
        row = texts[item.version_id, item.chunk_hash]
        hits.append(
            Hit(
                cid=item.cid,
                version_id=item.version_id,
                num=row.num,
                code_id=row.code_id,
                chunk_hash=row.chunk_hash,
                text=row.body,
                score=item.score,
                valid=DateRange(row.valid_from, row.valid_to),
                context=row.prefix,
            )
        )
    return hits


def _corpus_digest(conn: Connection) -> str:
    """The store, the chunks and the index definitions."""
    row = conn.execute(
        "SELECT (SELECT sha256 FROM corpus_state), "
        "(SELECT md5(string_agg(version_id || ':' || position || ':' || encode(hash, 'hex'), ',' "
        "ORDER BY version_id, position)) FROM chunk_version), "
        "pg_get_indexdef(to_regclass('chunk_bm25')), "
        "(SELECT string_agg(extname || extversion, ',' ORDER BY extname) FROM pg_extension)"
    ).fetchone()
    return hashlib.sha256(json.dumps(row, default=str).encode()).hexdigest()


def _code_digest() -> str:
    digest = hashlib.sha256()
    for source in SOURCES:
        digest.update(hashlib.sha256(source.read_bytes()).digest())
    return digest.hexdigest()
