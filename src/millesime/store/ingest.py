"""Load the corpus into the store, replacing what was there."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import psycopg
from psycopg.rows import TupleRow
from psycopg.types.range import Range

from millesime.config import Settings
from millesime.data.corpus import RawVersion, load_versions
from millesime.store.intervals import quarantine_reason, resolve_intervals
from millesime.store.migrate import migrate


@dataclass(frozen=True, slots=True)
class IngestReport:
    rows: int
    quarantined: dict[str, int]
    winners: int
    intervals: int


def ingest(conn: psycopg.Connection[TupleRow], versions: Sequence[RawVersion]) -> IngestReport:
    """Rewrite the three store tables in one transaction, so readers never see half a corpus."""
    reasons = {
        version.version_id: reason
        for version in versions
        if (reason := quarantine_reason(version)) is not None
    }
    intervals = resolve_intervals(versions)
    with conn.transaction(), conn.cursor() as cursor:
        # No CASCADE: if other tables come to reference these rows, emptying them must be explicit.
        cursor.execute("TRUNCATE article_version, version_interval, quarantine")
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
    return IngestReport(
        rows=len(versions),
        quarantined=dict(Counter(reasons.values())),
        winners=len({i.version_id for i in intervals}),
        intervals=len(intervals),
    )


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
