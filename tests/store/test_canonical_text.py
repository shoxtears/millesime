from datetime import date
from decimal import Decimal

import pytest

from millesime.article_text import article_text
from millesime.config import Settings
from millesime.data.corpus import load_versions
from millesime.index.chunker import chunk_article
from millesime.quantities import normalise
from millesime.store.intervals import resolve_intervals
from millesime.store.query import ArticleVersion


def test_a_version_gives_its_canonical_text() -> None:
    version = ArticleVersion(
        cid="C",
        version_id="V",
        code_id="X",
        num="1",
        version_no=Decimal(1),
        status="VIGUEUR",
        section_path="",
        body_html="<p>Le taux est de 5\u00a0%.</p><table><tr><td>a</td><td>b</td></tr></table>",
        body_text="Le taux est de 5 % .ab",
        nota="",
        valid_from=date(2000, 1, 1),
        valid_to=None,
    )

    assert version.text == "Le taux est de 5 %. a | b"


@pytest.mark.corpus
def test_every_chunk_line_is_in_the_canonical_text() -> None:
    versions = load_versions(Settings.load().data_dir)
    winners = {interval.version_id for interval in resolve_intervals(versions)}
    missing: list[str] = []
    for version in versions:
        if version.version_id not in winners:
            continue

        class Source:
            code_id, num, section_path = version.code_id, version.num, version.section_path
            body_html, body_text = version.html, version.text

        text = article_text(version.html, version.text)
        # An estimate in place of the tokenizers: it only moves where long lines are cut.
        for chunk in chunk_article(Source(), lambda part: len(part) // 4):
            if any(normalise(line) not in text for line in chunk.body.split("\n")):
                missing.append(version.version_id)
                break

    assert (len(winners), missing) == (31_741, [])
