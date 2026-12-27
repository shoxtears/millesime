import pytest

from millesime.article_text import article_lines, article_text


def test_links_add_no_space_and_table_cells_stay_apart() -> None:
    html = (
        '<p>Le droit prévu à <a href="x">l\'article 8</a>, au I, est de 3 %.</p>'
        "<table><tr><td>au o du 1</td><td>150 €</td></tr></table>"
    )

    assert article_text(html, "unused") == (
        "Le droit prévu à l'article 8, au I, est de 3 %. au o du 1 | 150 €"
    )


def test_lines_are_offsets_into_the_text() -> None:
    html = "<p>Sont  imposés\xa0:</p><p> \xa0 </p><p>1° L&rsquo;alcool ;<br/>2° Le tabac.</p>"

    text = article_text(html, "unused")

    assert [text[start:end] for start, end in article_lines(html, "unused")] == [
        "Sont imposés :",
        "1° L'alcool ;",
        "2° Le tabac.",
    ]


@pytest.mark.parametrize("html", ["", "<p></p>"])
def test_body_text_stands_in_for_missing_markup(html: str) -> None:
    expected = "" if html else "Le taux est de 3 %."

    assert article_text(html, "Le taux  est de 3 %.") == expected
