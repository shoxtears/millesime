# ruff: noqa: RUF001 -- the dash of French statutory numbering is what is under test.
import html
import re
from dataclasses import dataclass

import pytest

from millesime.config import Settings
from millesime.data.corpus import load_versions
from millesime.index.chunker import MAX_TOKENS, chunk_article


@dataclass(frozen=True)
class Source:
    body_html: str
    body_text: str = ""
    code_id: str = "LEGITEXT000006069577"
    num: str = "39"
    section_path: str = "Livre premier > Titre premier > Impôt sur le revenu"


def words(text: str) -> int:
    return len(text.split())


def bodies(chunks):
    return [chunk.body for chunk in chunks]


def filler(n: int, stem: str = "mot") -> str:
    return " ".join(f"{stem}{i}" for i in range(n))


def test_short_article_is_one_chunk_with_code_number_and_last_two_sections():
    [chunk] = chunk_article(Source("<p>Le taux est fixé à 20 %.</p>"), words)

    assert (chunk.position, chunk.path, chunk.body) == (0, "", "Le taux est fixé à 20 %.")
    assert chunk.prefix == "CGI, article 39\nTitre premier > Impôt sur le revenu"
    assert chunk.text == f"{chunk.prefix}\n{chunk.body}"


def test_nothing_that_looks_like_a_tag_but_is_not_one_is_dropped():
    [chunk] = chunk_article(Source("<p>revenu :<DA    1° Primes <R> et imp<CB>ts</p>"), words)

    assert chunk.body == "revenu :<DA 1° Primes <R> et imp<CB>ts"


def test_inline_tags_do_not_split_words_and_nbsp_is_kept():
    [chunk] = chunk_article(Source("<p>Le 1<sup>er</sup> janvier, 10\u202f000 €</p>"), words)

    assert chunk.body == "Le 1er janvier, 10\u202f000 €"


def test_table_row_is_one_line_with_cells_joined():
    markup = "<table><tr><th><p>A</p></th><th>B<br/></th></tr><tr><td>1</td><td></td></tr></table>"

    [chunk] = chunk_article(Source(markup), words)

    assert chunk.body == "A | B\n1 |"


def test_split_table_repeats_the_header_row_in_the_prefix():
    rows = "".join(f"<tr><td>ligne{i}</td><td>{filler(40)}</td></tr>" for i in range(30))
    markup = f"<p>Le tarif est :</p><table><tr><td>Catégorie</td><td>Tarif</td></tr>{rows}</table>"

    chunks = chunk_article(Source(markup), words)

    assert len(chunks) > 1
    assert all("Catégorie | Tarif" in chunk.prefix for chunk in chunks[1:])
    assert all(line.startswith("ligne") for line in chunks[1].body.split("\n"))


def test_siblings_are_packed_and_paths_name_the_enclosing_units():
    markup = "".join(
        f"<p>{line}</p>"
        for line in [
            f"I. – {filler(300)}",
            "II. – Sont exonérés :",
            f"1° {filler(200)}",
            "2° Les vins :",
            f"a. {filler(300)}",
            f"b) {filler(100)}",
            f"c. {filler(100)}",
            f"III. – {filler(20)}",
        ]
    )

    chunks = chunk_article(Source(markup), words)

    assert [chunk.path for chunk in chunks] == ["I", "II", "II > 2°", "II > 2° > c", "III"]
    assert chunks[1].body.startswith("II. – Sont exonérés :\n1° ")
    assert chunks[3].body.startswith("c. ")
    assert "2° Les vins :" in chunks[3].prefix
    assert chunks[4].body.startswith("III. – ")


def test_chunk_starting_in_a_dash_list_carries_the_introducing_line():
    items = "".join(f"<p>– {i} F pour {filler(100)} ;</p>" for i in range(10))

    chunks = chunk_article(Source(f"<p>Le droit est fixé à :</p>{items}"), words)

    assert len(chunks) > 1
    assert all("Le droit est fixé à :" in chunk.prefix for chunk in chunks[1:])


def test_long_unit_splits_at_sentence_ends_then_at_words():
    sentences = " ".join(f"Phrase {filler(60)}." for _ in range(20))
    endless = filler(1500)

    chunks = chunk_article(Source(f"<p>{sentences}</p><p>{endless}</p>"), words)

    assert all(words(chunk.text) <= MAX_TOKENS for chunk in chunks)
    assert all(chunk.body.endswith(".") for chunk in chunks[:2])
    assert " ".join(" ".join(bodies(chunks)).split()) == f"{sentences} {endless}"


def test_word_longer_than_the_limit_is_cut():
    chunks = chunk_article(Source(f"<p>{'x' * 3000}</p>"), len)

    assert all(len(chunk.text) <= MAX_TOKENS for chunk in chunks)
    assert "".join(bodies(chunks)) == "x" * 3000


def test_over_long_prefix_loses_the_intro_before_the_body_is_cut():
    intro = f"Intro {filler(600, 'long')} :"
    markup = f"<p>{intro}</p><p>1° {filler(300)}</p><p>2° {filler(300)}</p>"

    chunks = chunk_article(Source(markup), words)

    assert all(words(chunk.text) <= MAX_TOKENS for chunk in chunks)
    assert chunks[-1].body == f"2° {filler(300)}"
    assert "Intro long0" in chunks[-1].prefix
    assert chunks[-1].prefix.startswith("CGI, article 39\nTitre premier")


def test_text_without_block_tags_is_split_at_its_inline_markers():
    first, second, third = filler(300), filler(300), filler(300)
    markup = f"1. Les contribuables {first} : a) Le nom {second} ; b) Le droit {third}."

    chunks = chunk_article(Source(markup), words)

    assert [chunk.path for chunk in chunks] == ["1", "1 > a", "1 > b"]


def test_body_text_is_used_when_there_is_no_html():
    assert bodies(chunk_article(Source("", body_text="Abrogé."), words)) == ["Abrogé."]
    assert chunk_article(Source(""), words) == []


BLOCK_TAG = re.compile(r"</?(?:p|br|div|tr|td|th|table|tbody|center)(?![\w-])[^<>]*>", re.I)
INLINE_TAG = re.compile(r"</?(?:a|sup|sub|font|b|strong|em|col|colgroup)(?![\w-])[^<>]*>", re.I)


def plain(markup: str) -> str:
    return html.unescape(INLINE_TAG.sub("", BLOCK_TAG.sub(" ", markup)))


def comparable(text: str) -> str:
    # The chunker joins table cells with " | ", which the source does not contain.
    return " ".join(text.replace("|", " ").split())


@pytest.mark.corpus
def test_chunks_rebuild_article_text():
    def estimate(text: str) -> int:
        return len(text) // 4

    versions = load_versions(Settings.load().data_dir)
    wrong = []
    for v in versions:
        source = Source(v.html, v.text, v.code_id, v.num, v.section_path)
        chunks = chunk_article(source, estimate)
        if comparable(" ".join(bodies(chunks))) != comparable(plain(v.html or v.text)):
            wrong.append(v.version_id)

    assert (len(versions) > 32_000, wrong) == (True, [])
