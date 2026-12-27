from collections import Counter
from datetime import date, timedelta
from itertools import pairwise
from typing import LiteralString

import psycopg
import pytest
from psycopg import sql

from millesime.config import Settings
from millesime.data.corpus import load_questions, load_versions
from millesime.store import ingest as ingest_module
from millesime.store.ingest import ingest
from millesime.store.migrate import migrate
from millesime.store.query import Store, snapshot

pytestmark = [pytest.mark.db, pytest.mark.corpus]

ANNEX_ARTICLE = "LEGIARTI000006295155"
ARTICLE_1679_QUINQUIES = "LEGIARTI000006312709"


@pytest.fixture
def store(ingested):
    return Store(ingested.connection)


def content_hashes(connection):
    tables: list[tuple[LiteralString, LiteralString]] = [
        ("article_version", "version_id"),
        ("version_interval", "cid, valid"),
        ("quarantine", "version_id"),
    ]
    hashes = []
    for table, key in tables:
        query = sql.SQL(
            "SELECT count(*), md5(string_agg(t::text, E'\\n' ORDER BY {key})) FROM {table} t"
        ).format(key=sql.SQL(key), table=sql.Identifier(table))
        hashes.append(connection.execute(query).fetchone())
    return hashes


def test_counts(ingested):
    report = ingested.report

    assert report.quarantined == {
        "empty_or_inverted_interval": 662,
        "never_took_effect": 6,
        "start_not_fixed": 3,
    }
    assert report.rows - sum(report.quarantined.values()) == 31_765
    assert report.winners == 31_741
    assert report.intervals == 31_761
    stored = content_hashes(ingested.connection)
    assert [count for count, _ in stored] == [report.rows, 31_761, 671]


@pytest.mark.parametrize(
    ("cid", "on", "expected"),
    [
        (ANNEX_ARTICLE, date(1978, 1, 1), "LEGIARTI000006295157"),
        (ANNEX_ARTICLE, date(1979, 10, 1), "LEGIARTI000006295155"),
        (ANNEX_ARTICLE, date(2020, 1, 1), "LEGIARTI000006295157"),
        (ARTICLE_1679_QUINQUIES, date(2010, 2, 1), "LEGIARTI000022892175"),
    ],
)
def test_winner_identity(store, cid, on, expected):
    found = store.in_force(cid, on)

    assert found is not None
    assert found.version_id == expected


def test_fiscalqa_golds_in_force(store):
    questions = load_questions(Settings.load().data_dir)

    misses = [
        question.qid
        for question in questions
        if (found := store.in_force(question.article_cid, question.date_anchor)) is None
        or found.version_id != question.version_id
    ]

    assert (len(questions), misses) == (209, [])


def test_day_of_change_belongs_to_new_version(store):
    timeline = store.timeline(ANNEX_ARTICLE)
    changes = [(old, new) for old, new in pairwise(timeline) if old.valid_to == new.valid_from]

    assert changes
    for old, new in changes:
        assert store.in_force(ANNEX_ARTICLE, new.valid_from) == new
        assert store.in_force(ANNEX_ARTICLE, new.valid_from - timedelta(days=1)) == old


def test_timeline_is_ordered_and_version_returns_its_first_interval(store):
    timeline = store.timeline(ANNEX_ARTICLE)
    repeated, count = Counter(v.version_id for v in timeline).most_common(1)[0]

    assert [v.valid_from for v in timeline] == sorted(v.valid_from for v in timeline)
    assert count > 1
    assert store.version(repeated) == next(v for v in timeline if v.version_id == repeated)


def test_version_carries_the_upstream_fields(store):
    upstream = next(
        v for v in load_versions(Settings.load().data_dir) if v.version_id == "LEGIARTI000022892175"
    )

    stored = store.version(upstream.version_id)

    assert stored is not None
    assert (stored.cid, stored.code_id, stored.num) == (
        upstream.cid,
        upstream.code_id,
        upstream.num,
    )
    assert (stored.version_no, stored.status) == (upstream.version_no, upstream.status)
    assert (stored.body_text, stored.body_html, stored.nota, stored.section_path) == (
        upstream.text,
        upstream.html,
        upstream.nota,
        upstream.section_path,
    )


def test_quarantined_and_unknown_versions_are_not_served(ingested, store):
    row = ingested.connection.execute("SELECT version_id FROM quarantine LIMIT 1").fetchone()
    assert row is not None

    assert store.version(row[0]) is None
    assert store.version("LEGIARTI_UNKNOWN") is None
    assert store.in_force("LEGIARTI_UNKNOWN", date(2020, 1, 1)) is None


@pytest.mark.parametrize("spelling", ["L. 16 B", "L16 B", "l 16 b", "L.\u00a016\u202fB"])
def test_find_ignores_spacing_case_and_dots(store, spelling):
    on = date(2020, 1, 1)

    found = store.find(spelling, on)

    assert found
    assert found == store.find("L16 B", on)
    assert all(v.num.replace(".", "").replace(" ", "").upper() == "L16B" for v in found)


def test_find_filters_by_code_and_returns_every_interval_without_a_date(store):
    everything = store.find("L16 B")
    cid = everything[0].cid

    assert [v for v in everything if v.cid == cid] == store.timeline(cid)
    assert store.find("L16 B", code_id=everything[0].code_id) == everything
    assert store.find("L16 B", code_id="LEGITEXT_UNKNOWN") == []


def test_snapshot_composes_into_a_query(ingested, store):
    on = date(2010, 2, 1)
    query = sql.SQL("SELECT s.version_id FROM ({snapshot}) s WHERE s.cid = %s").format(
        snapshot=snapshot(on)
    )

    rows = ingested.connection.execute(query, [ARTICLE_1679_QUINQUIES]).fetchall()

    assert rows == [("LEGIARTI000022892175",)]


def test_ingest_twice_changes_nothing(ingested):
    before = content_hashes(ingested.connection)

    report = ingest(ingested.connection, load_versions(Settings.load().data_dir))

    assert report == ingested.report
    assert content_hashes(ingested.connection) == before


def test_overlap_is_rejected_by_the_database(ingested):
    connection = ingested.connection
    insert = """
        INSERT INTO version_interval
        SELECT cid, daterange('2019-01-01', '2021-01-01'), version_id
        FROM article_version WHERE version_id = 'LEGIARTI000006295157'
    """

    with pytest.raises(psycopg.errors.ExclusionViolation), connection.transaction():
        connection.execute(insert)


def test_ingest_rewrites_the_store_only_when_the_corpus_differs(test_database):
    versions = load_versions(Settings.load().data_dir)
    sample = [v for v in versions if v.cid == ANNEX_ARTICLE]
    with psycopg.connect(test_database) as connection:
        connection.execute("CREATE SCHEMA ingest_test")
        connection.execute("SET LOCAL search_path TO ingest_test, public")
        migrate(connection)
        ingest(connection, sample)
        connection.execute("INSERT INTO chunk (hash, prefix, body) VALUES ('\\x00', 'p', 'b')")
        connection.execute(
            "INSERT INTO chunk_version SELECT version_id, 0, '\\x00', '' "
            "FROM version_interval LIMIT 1"
        )
        count = "SELECT count(*) FROM chunk_version"

        ingest(connection, sample[::-1])
        unchanged = connection.execute(count).fetchone()
        ingest(connection, sample[:-1])
        changed = connection.execute(count).fetchone()
        stored = connection.execute("SELECT count(*) FROM article_version").fetchone()
        connection.rollback()

    assert (unchanged, changed, stored) == ((1,), (0,), (len(sample) - 1,))


def test_a_change_to_the_code_that_shapes_the_rows_rewrites_the_store(
    test_database, monkeypatch, tmp_path
):
    assert {path.name for path in ingest_module.SHAPING_SOURCES} == {"ingest.py", "intervals.py"}
    assert all(path.is_file() for path in ingest_module.SHAPING_SOURCES)
    source = tmp_path / "rules.py"
    source.write_text("latest start wins")
    monkeypatch.setattr(ingest_module, "SHAPING_SOURCES", (source,))
    sample = [v for v in load_versions(Settings.load().data_dir) if v.cid == ANNEX_ARTICLE]
    with psycopg.connect(test_database) as connection:
        connection.execute("CREATE SCHEMA ingest_test")
        connection.execute("SET LOCAL search_path TO ingest_test, public")
        migrate(connection)
        ingest(connection, sample)
        connection.execute("INSERT INTO chunk (hash, prefix, body) VALUES ('\\x00', 'p', 'b')")
        connection.execute(
            "INSERT INTO chunk_version SELECT version_id, 0, '\\x00', '' "
            "FROM version_interval LIMIT 1"
        )
        count = "SELECT count(*) FROM chunk_version"

        ingest(connection, sample)
        unchanged = connection.execute(count).fetchone()
        source.write_text("highest version wins")
        ingest(connection, sample)
        changed = connection.execute(count).fetchone()
        connection.rollback()

    assert (unchanged, changed) == ((1,), (0,))
