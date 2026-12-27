import json
import subprocess
from collections import defaultdict
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from millesime.bench.eligibility import WINDOW_START
from millesime.bench.splits import (
    ProtocolError,
    Quotas,
    SplitQuota,
    apportion,
    draw,
    near_copies,
    read_protocol,
    write,
)
from millesime.config import Settings
from millesime.data.corpus import RawVersion, load_versions
from millesime.store.intervals import resolve_intervals

FREEZE = date(2026, 8, 5)
FISCAL = frozenset({"fiscal"})
QUOTAS = Quotas(
    dev=SplitQuota(
        explicit_twin=2, implicit_date=1, comparison=1, refusal=1, outside_corpus=3, dateless=1
    ),
    calibration=SplitQuota(
        explicit_twin=2, implicit_date=1, comparison=1, refusal=1, outside_corpus=3, dateless=1
    ),
    test=SplitQuota(
        explicit_twin=4, implicit_date=2, comparison=2, refusal=2, outside_corpus=3, dateless=2
    ),
)
COMMIT = "1" * 40


def version(
    cid: str,
    number: int,
    text: str,
    start: date,
    end: date = date(2999, 1, 1),
    nota: str = "",
) -> RawVersion:
    return RawVersion(
        version_id=f"{cid}-{number}",
        cid=cid,
        num=cid,
        status="VIGUEUR",
        html=f"<p>{text}</p>",
        text=text,
        nota=nota,
        start=start,
        end=end,
        version_no=Decimal(number),
        code_id="LEGITEXT000006069577",
        section_path="",
    )


def changing(cid: str, nota: str = "") -> list[RawVersion]:
    # Every word group carries the article name, so that no two articles look alike.
    body = f"Le droit {cid} frappant les actes {cid} déposés au greffe {cid} est fixé à {{}} net."
    return [
        version(cid, 1, body.format("3 %"), date(1990, 1, 1), date(2005, 3, 1), nota),
        version(cid, 2, body.format("4 %"), date(2005, 3, 1), nota=nota),
    ]


def long(cid: str) -> str:
    return f"Les redevables {cid} tiennent le registre {cid} des opérations {cid} en cours. " * 4


def corpus() -> list[RawVersion]:
    versions = [v for n in range(40) for v in changing(f"eligible{n:02}")]
    versions += changing("fiscal")
    for n in range(8):
        versions += changing(f"noted{n}", nota="Applicable aux exercices clos.")
    for n in range(20):
        versions.append(
            version(f"repealed{n}", 1, long(f"repealed{n}"), date(1985, 1, 1), date(2001, 1, 1))
        )
    for n in range(30):
        versions.append(version(f"plain{n}", 1, long(f"plain{n}"), date(1979, 7, 1)))
    versions.append(version("short", 1, "Abrogé.", date(1979, 7, 1)))
    return versions


def table(commit: str = COMMIT):
    return draw(commit, corpus(), QUOTAS, fiscal_cids=FISCAL)


def test_splits_share_no_article() -> None:
    cids = [row.cid for row in table().rows]

    assert len(cids) == len(set(cids))


def test_pools_claim_in_order() -> None:
    by_cid = {row.cid: (row.split, row.category) for row in table().rows}

    assert by_cid["fiscal"] == ("fiscalqa", "")
    assert {by_cid[f"noted{n}"][1] for n in range(8)} == {"dateless"}
    assert "refusal" in {by_cid[f"repealed{n}"][1] for n in range(20)}
    assert {by_cid[f"plain{n}"] for n in range(30)} >= {("train", "")}
    assert by_cid.get("short", ("", "refusal"))[1] == "refusal"


def test_refusal_and_dateless_pools_stop_at_five_times_their_quota() -> None:
    quotas = QUOTAS.model_copy(
        update={"test": QUOTAS.test.model_copy(update={"refusal": 0, "dateless": 0})}
    )

    rows = draw(COMMIT, corpus(), quotas, fiscal_cids=FISCAL).rows

    assert sum(r.category == "refusal" for r in rows) == 10
    assert sum(r.category == "dateless" for r in rows) == 8  # fewer than the cap of 10


def test_refusal_rows_go_a_a_c_in_rank_order() -> None:
    rows = [r for r in table().rows if r.category == "refusal"]

    assert len(rows) == 20
    for split, size in (("dev", 5), ("calibration", 5), ("test", 10)):
        kinds = [r.refusal_kind for r in rows if r.split == split]
        assert kinds == list("aacaacaaca")[:size]
    for row in rows:
        assert row.refusal_kind == ("a" if row.cid.startswith("repealed") else "c")


def test_a_hole_between_two_versions_is_no_repeal() -> None:
    versions = []
    for n in range(30):
        versions += [
            version(f"holed{n}", 1, long(f"holed{n}"), date(1979, 7, 1), date(1980, 1, 11)),
            version(f"holed{n}", 2, long(f"holed{n}"), date(1981, 3, 21)),
        ]
    versions.append(version("created", 1, long("created"), date(1990, 1, 1)))
    versions.append(version("ended", 1, long("ended"), date(1979, 7, 1), date(2000, 1, 1)))

    rows = draw(COMMIT, versions, QUOTAS, fiscal_cids=FISCAL).rows

    assert {r.cid for r in rows if r.refusal_kind == "a"} == {"created", "ended"}


PREAMBLE = (
    "Les personnes morales établies dans la métropole tiennent à la disposition du service "
    "compétent un état détaillé des sommes versées à leurs associés, accompagné des pièces "
    "justificatives qui permettent d'en vérifier la nature, le montant et la date du versement, "
    "ainsi que l'identité complète de chacun des bénéficiaires."
)


def with_preamble(cid: str) -> list[RawVersion]:
    """A changing article whose first paragraph copies that of others."""
    body = f"{PREAMBLE}</p><p>Le droit {cid} du greffe {cid} est de {{}} par acte {cid} net."
    return [
        version(cid, 1, body.format("3 %"), date(1990, 1, 1), date(2005, 3, 1)),
        version(cid, 2, body.format("4 %"), date(2005, 3, 1)),
    ]


def test_one_eligible_article_is_kept_per_group_of_near_copies() -> None:
    versions = [*with_preamble("first"), *with_preamble("second"), *with_preamble("third")]
    versions += changing("other")

    result = draw(COMMIT, versions, QUOTAS, fiscal_cids=FISCAL)

    assert len({r.cid for r in result.rows} & {"first", "second", "third"}) == 1
    assert "other" in {r.cid for r in result.rows}
    assert result.rules["near_copy_eligible_dropped"] == 2


def test_near_copy_of_a_fiscalqa_article_is_dropped() -> None:
    versions = [*with_preamble("fiscal"), *with_preamble("shadow"), *changing("other")]

    result = draw(COMMIT, versions, QUOTAS, fiscal_cids=FISCAL)

    assert {r.cid for r in result.rows} == {"fiscal", "other"}
    assert result.rules["near_copy_of_fiscalqa_dropped"] == 1


def test_training_holds_no_near_copy_of_a_benchmark_article() -> None:
    quotas = QUOTAS.model_copy(
        update={
            split: QUOTAS.of(split).model_copy(update={"refusal": 0})
            for split in ("dev", "calibration", "test")
        }
    )
    versions = [*with_preamble("source")]
    versions.append(version("copycat", 1, PREAMBLE, date(1979, 7, 1)))
    versions.append(version("unrelated", 1, long("unrelated"), date(1979, 7, 1)))

    result = draw(COMMIT, versions, quotas, fiscal_cids=FISCAL)

    assert {r.cid for r in result.rows if r.split == "train"} == {"unrelated"}
    assert result.rules["near_copy_removed_from_train"] == 1


@pytest.mark.corpus
def test_known_near_copies() -> None:
    versions = load_versions(Settings.load().data_dir)
    cids = {v.num: v.cid for v in versions if v.code_id == "LEGITEXT000006069577"}
    copies = near_copies(versions)

    for one, other in (("927", "928"), ("653", "662"), ("1840 H", "1840 I"), ("1609 D", "1609 C")):
        assert cids[other] in copies.of(cids[one]), (one, other)


def test_drawn_change_prefers_a_new_amount_to_a_restatement_in_euros() -> None:
    versions = []
    for n in range(30):
        body = f"Le droit euro{n} du greffe euro{n} est de {{}} par acte euro{n} net."
        versions += [
            version(f"euro{n}", 1, body.format("100 F"), date(1990, 1, 1), date(2002, 1, 1)),
            version(f"euro{n}", 2, body.format("15 €"), date(2002, 1, 1), date(2010, 1, 1)),
            version(f"euro{n}", 3, body.format("40 €"), date(2010, 1, 1)),
        ]
        plain = f"Le droit flat{n} du greffe flat{n} est de {{}} par acte flat{n} net."
        versions += [
            version(f"flat{n}", 1, plain.format("100 F"), date(1990, 1, 1), date(2002, 1, 1)),
            version(f"flat{n}", 2, plain.format("15 €"), date(2002, 1, 1)),
        ]

    rows = [r for r in draw(COMMIT, versions, QUOTAS, fiscal_cids=FISCAL).rows if r.old_date]

    kinds = {(r.cid[:4], r.change_kind) for r in rows}
    assert kinds == {("euro", "amount"), ("flat", "restated_in_euros")}


def test_only_clean_changes_are_drawn_when_there_is_one() -> None:
    versions = []
    for n in range(30):
        body = f"Le droit mixed{n} du greffe mixed{n} est de {{}} au-delà de {{}} par acte net."
        versions += [
            version(
                f"mixed{n}", 1, body.format("3 %", "100 F"), date(1990, 1, 1), date(2000, 1, 1)
            ),
            version(
                f"mixed{n}", 2, body.format("4 %", "100 F"), date(2000, 1, 1), date(2010, 1, 1)
            ),
            version(f"mixed{n}", 3, body.format("5 %", "900 F"), date(2010, 1, 1)),
        ]

    drawn = [r for r in draw(COMMIT, versions, QUOTAS, fiscal_cids=FISCAL).rows if r.old_date]

    # Each article also has changes across the version that moved the other amount.
    assert len(drawn) == 30
    assert all(r.clean for r in drawn)
    assert {(r.old_version[-1], r.new_version[-1]) for r in drawn} == {("1", "2")}


def test_quotas_are_respected() -> None:
    counts = table().counts

    assert counts["dev"] == {
        "explicit_twin": 5,
        "implicit_date": 3,
        "comparison": 2,
        "refusal": 5,
        "dateless": 2,
    }
    assert counts["calibration"] == counts["dev"]
    assert counts["test"] == {
        "explicit_twin": 10,
        "implicit_date": 5,
        "comparison": 5,
        "refusal": 10,
        "dateless": 4,
    }


def test_ranks_run_from_one_in_every_pool() -> None:
    pools: dict[tuple[str, str], list[int]] = {}
    for row in table().rows:
        pools.setdefault((row.split, row.category), []).append(row.rank)

    assert all(ranks == list(range(1, len(ranks) + 1)) for ranks in pools.values())


def test_dates_lie_inside_their_intervals() -> None:
    drawn = [r for r in table().rows if r.category in ("explicit_twin", "comparison")]
    assert drawn
    for row in drawn:
        assert row.old_date is not None
        assert row.new_date is not None
        assert (row.old_version, row.new_version) == (f"{row.cid}-1", f"{row.cid}-2")
        assert row.change_index == 0
        assert date(1990, 1, 16) <= row.old_date <= date(2005, 3, 1) - timedelta(days=15)
        assert date(2005, 3, 16) <= row.new_date <= FREEZE


def test_dates_stay_inside_the_window() -> None:
    """Versions from before 1979-07-01 are dated only from 15 days into the window."""
    old_start, window_side_end = date(1950, 4, 30), date(1980, 1, 19)
    versions = []
    for n in range(30):
        body = f"Le droit early{n} frappant les actes early{n} du greffe early{n} est de {{}} net."
        versions += [
            version(f"early{n}", 1, body.format("3 %"), old_start, window_side_end),
            version(f"early{n}", 2, body.format("4 %"), window_side_end),
        ]
        versions += [
            version(f"gone{n}", 1, body.replace("early", "gone").format("3 %"), old_start,
                    date(1979, 7, 1)),
            version(f"gone{n}", 2, body.replace("early", "gone").format("4 %"), date(1979, 7, 1)),
        ]  # fmt: skip

    rows = draw(COMMIT, versions, QUOTAS, fiscal_cids=FISCAL).rows

    drawn = [r for r in rows if r.change_index is not None]
    assert {r.cid[:4] for r in drawn} == {"earl"}
    assert len(drawn) == 30
    for row in drawn:
        assert row.old_date is not None
        assert date(1979, 7, 16) <= row.old_date <= window_side_end - timedelta(days=15)


def test_a_version_of_31_days_leaves_two_days_to_draw_from() -> None:
    versions = []
    for n in range(40):
        body = f"Le droit brief{n} frappant les actes brief{n} du greffe brief{n} est de {{}} net."
        start, end = date(2000, 1, 1), date(2000, 2, 1)
        versions += [
            version(f"brief{n}", 1, body.format("3 %"), start, end),
            version(f"brief{n}", 2, body.format("4 %"), end),
        ]

    rows = draw(COMMIT, versions, QUOTAS, fiscal_cids=FISCAL).rows

    drawn = {r.old_date for r in rows if r.old_date}
    assert drawn == {date(2000, 1, 16), date(2000, 1, 17)}


@pytest.mark.corpus
def test_every_drawn_date_is_15_days_from_both_ends_of_its_version() -> None:
    """Article 72 D is among them: it was asked for 2002-03-19, twelve days before its end."""
    versions = load_versions(Settings.load().data_dir)
    intervals = defaultdict(list)
    for interval in resolve_intervals(versions):
        intervals[interval.version_id].append(interval)
    margin = timedelta(days=15)
    targets = {  # those of the protocol, section 2
        "dev": (24, 22, 14, 17, 8, 15),
        "calibration": (36, 33, 21, 20, 10, 20),
        "test": (120, 110, 70, 54, 26, 40),
    }
    quotas = Quotas.model_validate(
        {k: dict(zip(SplitQuota.model_fields, v, strict=True)) for k, v in targets.items()}
    )
    checked, of_72_d = 0, 0

    # The second commit is the one whose draw puts 72 D before that end.
    for commit in (COMMIT, "1" * 40):
        for row in draw(commit, versions, quotas).rows:
            for version_id, day in (
                (row.old_version, row.old_date),
                (row.new_version, row.new_date),
            ):
                if day is None:
                    continue
                assert any(
                    max(i.valid_from, WINDOW_START) + margin <= day <= FREEZE
                    and (i.valid_to is None or day <= i.valid_to - margin)
                    for i in intervals[version_id]
                ), (row.num, day)
                checked += 1
                of_72_d += row.num == "72 D"
    assert checked > 1000
    assert of_72_d


def test_same_commit_same_bytes(tmp_path: Path) -> None:
    for name in ("a", "b"):
        write(table(), tmp_path / name, {"corpus": "abc"})

    for file in ("articles.csv", "manifest.json"):
        assert (tmp_path / "a" / file).read_bytes() == (tmp_path / "b" / file).read_bytes()
    manifest = json.loads((tmp_path / "a" / "manifest.json").read_text())
    assert manifest["protocol_commit"] == COMMIT
    assert manifest["dataset_sha256"] == {"corpus": "abc"}
    assert manifest["quotas"]["test"]["comparison"] == 2
    header, *lines = (tmp_path / "a" / "articles.csv").read_text().splitlines()
    assert header.endswith("change_index,clean,refusal_kind,change_kind")
    assert any(line.endswith(",0,true,,amount") for line in lines)
    assert manifest["rules"]["refusal_taken_a"] == 15


def test_another_commit_another_draw() -> None:
    assert table().rows != table("2" * 40).rows


def test_apportion_by_largest_remainder() -> None:
    assert apportion(10, [1, 1, 1]) == [4, 3, 3]
    assert apportion(7, [100, 120, 300]) == [1, 2, 4]
    assert apportion(5, [0, 0]) == [0, 0]


def git(root: Path, *args: str) -> str:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.test"]
    command = ["git", "-C", str(root), *identity, *args]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()


def test_protocol_must_be_committed_and_unchanged(tmp_path: Path) -> None:
    git(tmp_path, "init", "-q")
    quotas = tmp_path / "data" / "splits" / "quotas.json"
    protocol = tmp_path / "docs" / "PREREGISTRATION.md"
    quotas.parent.mkdir(parents=True)
    protocol.parent.mkdir()
    quotas.write_text(QUOTAS.model_dump_json())
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-qm", "quotas only")
    with pytest.raises(ProtocolError, match=r"PREREGISTRATION\.md"):
        read_protocol(tmp_path, git(tmp_path, "rev-parse", "HEAD"))

    protocol.write_text("protocol")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-qm", "protocol")
    full = git(tmp_path, "rev-parse", "HEAD")

    assert read_protocol(tmp_path, full[:8]) == (full, QUOTAS)
    protocol.write_text("edited")
    with pytest.raises(ProtocolError, match="differs"):
        read_protocol(tmp_path, full)
