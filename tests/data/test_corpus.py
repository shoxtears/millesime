import json
from datetime import date, datetime
from pathlib import Path

import polars as pl
import pytest

from millesime.config import Settings
from millesime.data.corpus import CODE_NAMES, load_questions, load_versions


def write_versions(data_dir: Path, versions: list[str]) -> None:
    (data_dir / "data").mkdir(parents=True)
    count = len(versions)
    pl.DataFrame(
        {
            "id": [f"LEGIARTI{index:012}" for index in range(count)],
            "cid": ["LEGIARTI000000000000"] * count,
            "num": ["219"] * count,
            "etat": ["MODIFIE"] * count,
            "texte_html": ["<p>15 %</p>"] * count,
            "texte_clean": ["15 %"] * (count - 1) + [None],
            "nota": [""] * count,
            "date_debut": [datetime(2017, 1, 1)] * count,
            "date_fin": [datetime(2999, 1, 1)] * count,
            "code_id": ["LEGITEXT000006069577"] * count,
            "version": versions,
            "metadata": [json.dumps({"fullSectionsTitre": "Livre premier &gt; Titre"})]
            * (count - 1)
            + [None],
        }
    ).write_parquet(data_dir / "data" / "articles_cgi_versioned.parquet")


def test_version_numbers_sort_numerically(tmp_path: Path):
    write_versions(tmp_path, ["11.0", "9.0", "10.0"])

    ordered = sorted(load_versions(tmp_path), key=lambda version: version.version_no)

    assert [str(version.version_no) for version in ordered] == ["9.0", "10.0", "11.0"]


def test_versions_unescape_section_path_and_tolerate_missing_fields(tmp_path: Path):
    write_versions(tmp_path, ["1.0", "2.0"])

    first, last = load_versions(tmp_path)

    assert first.section_path == "Livre premier > Titre"
    assert (first.start, first.end) == (date(2017, 1, 1), date(2999, 1, 1))
    assert first.text == "15 %"
    assert (last.text, last.section_path) == ("", "")


@pytest.mark.corpus
def test_scored_questions_match_upstream_list_and_point_into_the_corpus():
    data_dir = Settings.load().data_dir
    listed = (data_dir / "data" / "benchmark" / "scored209_qids.txt").read_text().split()
    versions = {version.version_id: version for version in load_versions(data_dir)}

    questions = load_questions(data_dir)

    assert sorted(question.qid for question in questions) == sorted(listed)
    for question in questions:
        assert versions[question.version_id].cid == question.article_cid
        assert question.code in CODE_NAMES.values()
