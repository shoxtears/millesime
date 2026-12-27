"""Load the corpus into the store, replacing what was there."""

import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import astuple, dataclass
from pathlib import Path

import psycopg
from psycopg.rows import TupleRow
from psycopg.types.range import Range

from millesime.config import Settings
from millesime.data.corpus import RawVersion, load_versions
from millesime.store.intervals import Interval, quarantine_reason, resolve_intervals
from millesime.store.migrate import migrate

# The code that shapes the stored rows. The input alone does not tell whether the store is
# current: a changed column or rule has to rewrite it.
SHAPING_SOURCES: tuple[Path, ...] = (Path(__file__), Path(__file__).with_name("intervals.py"))


@dataclass(frozen=True, slots=True)
class IngestReport:
    rows: int
    quarantined: dict[str, int]
    winners: int
    intervals: int


def ingest(conn: psycopg.Connection[TupleRow], versions: Sequence[RawVersion]) -> IngestReport:
    """Rewrite the store in one transaction, so readers never see half a corpus.

    Nothing is written when the stored corpus already matches: rewriting would empty the
    chunk mapping and oblige the index to be rebuilt.
    """
    reasons = {
        version.version_id: reason
        for version in versions
        if (reason := quarantine_reason(version)) is not None
    }
    intervals = resolve_intervals(versions)
    digest = _content_hash(versions, intervals, reasons)
    with conn.transaction(), conn.cursor() as cursor:
        stored = cursor.execute("SELECT sha256 FROM corpus_state FOR UPDATE").fetchone()
        if stored != (digest,):
            _rewrite(cursor, versions, intervals, reasons)
            cursor.execute(
                "INSERT INTO corpus_state (sha256) VALUES (%s) "
                "ON CONFLICT (only_row) DO UPDATE SET sha256 = EXCLUDED.sha256",
                [digest],
            )
    return IngestReport(
        rows=len(versions),
        quarantined=dict(Counter(reasons.values())),
        winners=len({i.version_id for i in intervals}),
        intervals=len(intervals),
    )


def _content_hash(
    versions: Sequence[RawVersion], intervals: Sequence[Interval], reasons: Mapping[str, str]
) -> str:
    """Over everything a rewrite would store and the code that stores it."""
    digest = hashlib.sha256()
    for source in SHAPING_SOURCES:
        digest.update(hashlib.sha256(source.read_bytes()).digest())
    rows = sorted(versions, key=lambda v: (v.cid, v.version_id))
    for part in (*map(astuple, rows), *map(astuple, intervals), *sorted(reasons.items())):
        digest.update(json.dumps(part, default=str).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def _rewrite(
    cursor: psycopg.Cursor[TupleRow],
    versions: Sequence[RawVersion],
    intervals: Sequence[Interval],
    reasons: Mapping[str, str],
) -> None:
    # No CASCADE: emptying a table that references these rows must be explicit. Chunks and
    # embeddings stay, they depend on their text alone; the index build drops the unused ones.
    cursor.execute("TRUNCATE article_version, version_interval, quarantine, chunk_version")
    with cursor.copy(
        "COPY article_version (cid, version_id, code_id, num, version_no, status, "
        "section_path, body_html, body_text, nota, raw_start, raw_end) FROM STDIN"
    ) as copy:
        for v in versions:
            copy.write_row(
                (
                    v.cid,
                    v.version_id,
                    v.code_id,
                    v.num,
                    v.version_no,
                    v.status,
                    v.section_path,
                    v.html,
                    v.text,
                    v.nota,
                    v.start,
                    v.end,
                )
            )
    with cursor.copy("COPY version_interval (cid, valid, version_id) FROM STDIN") as copy:
        for i in intervals:
            copy.write_row((i.cid, Range(i.valid_from, i.valid_to, "[)"), i.version_id))
    with cursor.copy("COPY quarantine (version_id, reason) FROM STDIN") as copy:
        for item in reasons.items():
            copy.write_row(item)
    cursor.execute("ANALYZE article_version, version_interval, quarantine")


def main() -> None:
    settings = Settings.load()
    versions = load_versions(settings.data_dir)
    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        migrate(conn)
        report = ingest(conn, versions)
    print(f"{report.rows} versions, {report.winners} winners, {report.intervals} intervals")
    for reason, count in sorted(report.quarantined.items()):
        print(f"quarantined, {reason}: {count}")


if __name__ == "__main__":
    main()
