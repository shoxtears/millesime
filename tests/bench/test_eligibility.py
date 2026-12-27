from collections.abc import Sequence
from datetime import date
from decimal import Decimal

import pytest

from millesime.article_text import article_text
from millesime.bench.eligibility import (
    Change,
    change_kind,
    eligible_changes,
    exclusion_table,
    is_clean,
    sample_text,
    screen,
)
from millesime.config import Settings
from millesime.data.corpus import RawVersion, load_versions
from millesime.quantities import Unit, parse_quantity

CGI = "LEGITEXT000006069577"
NONE: frozenset[str] = frozenset()
OPEN = date(2999, 1, 1)


def article(
    cid: str,
    *bodies: str,
    nota: str = "",
    starts: Sequence[date] = (date(1990, 1, 1), date(2000, 1, 1), date(2010, 1, 1)),
) -> list[RawVersion]:
    """Versions in a row, one per body; a body is HTML paragraphs separated by newlines."""
    ends = [*starts[1 : len(bodies)], OPEN]
    return [
        RawVersion(
            version_id=f"{cid}-{index}",
            cid=cid,
            num=cid,
            status="VIGUEUR",
            html="".join(f"<p>{line}</p>" for line in body.split("\n")),
            text=" ".join(body.split("\n")),
            nota=nota,
            start=starts[index],
            end=ends[index],
            version_no=Decimal(index + 1),
            code_id=CGI,
            section_path="",
        )
        for index, body in enumerate(bodies)
    ]


def rate(value: str, subject: str = "les cessions de parts de sociétés civiles agricoles") -> str:
    return f"Le taux de la taxe applicable pour {subject} est fixé à {value} du prix exprimé."


def excluded_at(versions: list[RawVersion], fiscal: frozenset[str] = NONE) -> str | None:
    """The step that empties a one-article corpus, or None if the article stays."""
    steps = exclusion_table(versions, fiscal_cids=fiscal)
    return next((step.name for step in steps if step.after == 0), None)


def test_change_has_a_unit() -> None:
    versions = article("A", rate("3 %"), rate("4,50 %"))

    (change,) = eligible_changes(versions, fiscal_cids=NONE)

    assert (change.old.value, change.old.unit) == ("3", Unit.PERCENT)
    assert (change.new.value, change.new.unit) == ("4,50", Unit.PERCENT)
    assert change.kind == "same_unit"
    assert change.adjacent
    for side, version in zip((change.old, change.new), versions, strict=True):
        text = article_text(version.html, version.text)
        assert text[side.span_start : side.span_end] == side.span
        assert parse_quantity(side.value, side.unit) is not None
    assert (change.old.valid_from, change.old.valid_to) == (date(1990, 1, 1), date(2000, 1, 1))
    assert change.new.valid_to is None


@pytest.mark.parametrize(
    ("old", "new"),
    [("100.000 F", "100 000 F"), ("vingt-cinq ans", "25 ans"), ("12 mois", "un an")],
)
def test_same_amount_written_differently_is_no_change(old: str, new: str) -> None:
    versions = article("A", rate(old), rate(new))

    assert eligible_changes(versions, fiscal_cids=NONE) == []
    assert excluded_at(versions) == "amount replaced"


def test_francs_replaced_by_euros_is_a_conversion() -> None:
    (change,) = eligible_changes(article("A", rate("1 000 F"), rate("150 €")), fiscal_cids=NONE)

    assert change.kind == "currency_conversion"


@pytest.mark.parametrize("broken", ["304 898, 03 €", "304 898 ,03 €", "19, 6 %"])
def test_tail_of_a_number_written_with_a_space_is_no_amount(broken: str) -> None:
    versions = article("A", rate("1 000 F"), rate(broken))

    assert excluded_at(versions) == "amount replaced"


def test_percent_and_money_never_pair() -> None:
    """CGI art. 286: unrelated rules that share "pour les ventes au detail"."""
    versions = article(
        "A",
        "Le taux ci-dessus est porté à 1,80 p. 100 pour les ventes au détail réalisées par toute "
        "personne ou société.",
        "Les opérations au comptant sont inscrites globalement lorsqu'elles sont inférieures à "
        "76 € pour les ventes au détail et les services rendus à des particuliers.",
    )

    assert excluded_at(versions) == "amount replaced"


def test_months_replacing_years_is_a_change_of_unit() -> None:
    (change,) = eligible_changes(article("A", rate("2 ans"), rate("18 mois")), fiscal_cids=NONE)

    assert change.kind == "other_unit"


@pytest.mark.parametrize(
    ("starts", "step"),
    [
        # Ends on the first day of the window.
        ((date(1950, 4, 30), date(1979, 7, 1)), "31 days in force on both sides"),
        # Long in force, but only 30 days of it inside the window.
        ((date(1950, 4, 30), date(1979, 7, 31)), "31 days in force on both sides"),
        ((date(1950, 4, 30), date(1979, 8, 1)), None),
    ],
)
def test_days_in_force_count_from_the_start_of_the_window(
    starts: tuple[date, date], step: str | None
) -> None:
    versions = article("A", rate("3 %"), rate("4 %"), starts=starts)

    assert excluded_at(versions) == step


def test_value_drops_the_unit_and_its_link_word() -> None:
    old, new = rate("20 millions d'euros"), rate("30 millions de francs")

    (change,) = eligible_changes(article("A", old, new), fiscal_cids=NONE)

    assert (change.old.value, change.new.value) == ("20 millions", "30 millions")


def test_non_adjacent_versions_are_paired() -> None:
    versions = article("A", rate("3 %"), rate("4 %"), rate("5 %"))

    changes = eligible_changes(versions, fiscal_cids=NONE)

    assert [(c.old.value, c.new.value, c.adjacent) for c in changes] == [
        ("3", "4", True),
        ("3", "5", False),
        ("4", "5", True),
    ]


def test_sample_takes_one_change_per_article() -> None:
    versions = [
        *article("first", rate("3 %"), rate("4 %"), rate("5 %")),
        *article("second", rate("6 %", "les baux ruraux"), rate("7 %", "les baux ruraux")),
    ]

    text = sample_text(eligible_changes(versions, fiscal_cids=NONE))

    headers = [line for line in text.splitlines() if line.startswith("## ")]
    assert sorted(line.split("(")[1].split(")")[0] for line in headers) == ["first", "second"]


def test_table_counts_articles_step_by_step() -> None:
    versions = [
        *article("kept", rate("3 %"), rate("4 %")),
        *article("single", rate("3 %", "les ventes de fonds de commerce")),
        *article("fiscal", rate("6 %", "les baux ruraux"), rate("7 %", "les baux ruraux")),
    ]

    steps = exclusion_table(versions, fiscal_cids=frozenset({"fiscal"}))

    assert [(s.name, s.before, s.removed, s.after) for s in steps[:3]] == [
        ("two winning versions", 3, 1, 2),
        ("amount replaced", 2, 0, 2),
        ("not in FiscalQA", 2, 1, 1),
    ]
    assert steps[-1].after == 1
    assert len(steps) == 11


@pytest.mark.parametrize(
    "nota",
    [
        "Ces dispositions s'appliquent aux exercices clos à compter du 31 décembre 2005.",
        "Voir la loi n° 99-1172 du 30 décembre 1999, article 7.",
        "Ces dispositions entrent en vigueur le 1er juillet.",
        "Disposition en vigueur pour les cessions réalisées avant le 1er janvier 2004.",
        "(1) A compter du 1er janvier 1984.",
        "Se reporter aux conditions d'application prévues à l'article 7 de la loi n° 99-1172.",
        "Conformément à la loi, entre le 1er janvier et le 31 décembre, le minimum est majoré.",
        "Ces dispositions entrent en application au plus tôt le 1er janvier.",
        "Ces dispositions entreront en vigueur le 1er janvier.",
    ],
)
def test_application_conditions_excluded(nota: str) -> None:
    assert excluded_at(article("A", rate("3 %"), rate("4 %"), nota=nota)) == "no limiting nota"


@pytest.mark.parametrize(
    "nota",
    [
        "Modifications effectuées en conséquence de l'article 3 de la loi n° 92-1376.",
        "(1) Voir l'article 344 I bis de l'annexe III.",
        "Un décret en Conseil d'Etat fixe les modalités d'application du présent article.",
        "Modifié par l'article 1er du décret n° 2001-532 du 20 juin 2001.",
    ],
)
def test_nota_naming_the_amending_text_does_not_limit(nota: str) -> None:
    assert excluded_at(article("A", rate("3 %"), rate("4 %"), nota=nota)) is None


def test_clause_limiting_the_whole_article() -> None:
    clause = (
        "\nLes dispositions du présent article s'appliquent aux exercices ouverts à compter du "
        "1er janvier."
    )
    versions = article("A", rate("3 %") + clause, rate("4 %") + clause)

    assert excluded_at(versions) == "no clause limiting the article"


@pytest.mark.parametrize(
    "intro",
    [
        "Pour les exercices ouverts à compter du 1er janvier, sont imposés :",
        "Pour les cessions réalisées en 2004, sont imposés :",
        "Pour les ventes conclues avant le 1er mars, sont imposés :",
    ],
)
def test_date_condition_in_the_intro_line(intro: str) -> None:
    item = "a) Les produits des parts de sociétés civiles agricoles au taux de {} du montant."
    versions = article("A", f"{intro}\n{item.format('3 %')}", f"{intro}\n{item.format('4 %')}")

    assert excluded_at(versions) == "no date condition in the passage"


@pytest.mark.parametrize(
    "subject",
    [
        "les sociétés régies par la loi n° 66-537 du 24 juillet 1966",
        "les sommes visées par la loi de finances pour 2005",
        "les biens mentionnés à l'article 1929 du présent code",
        "les communes de plus de 2000 habitants du département",
    ],
)
def test_year_in_a_title_or_a_number_is_no_condition(subject: str) -> None:
    assert excluded_at(article("A", rate("3 %", subject), rate("4 %", subject))) is None


def test_context_is_the_chain_of_intro_lines() -> None:
    body = (
        "I. - Sont soumis à la taxe sur les conventions d'assurance :\n"
        "1° Au titre des contrats garantissant les risques agricoles :\n"
        "a) Les contrats souscrits par les exploitants individuels au taux de {} ;\n"
        "b) Les contrats collectifs au taux normal."
    )

    (change,) = eligible_changes(
        article("A", body.format("3 %"), body.format("4 %")), fiscal_cids=NONE
    )

    assert change.new.span == (
        "a) Les contrats souscrits par les exploitants individuels au taux de 4 % ;"
    )
    assert change.new.context == (
        "I. - Sont soumis à la taxe sur les conventions d'assurance : "
        "1° Au titre des contrats garantissant les risques agricoles :"
    )


@pytest.mark.parametrize(
    ("body", "span"),
    [
        (
            "Barème applicable aux redevables de la taxe sur les salaires\n"
            "Le taux est fixé à {} pour la première tranche de leur montant.",
            "Le taux est fixé à 4 % pour la première tranche de leur montant.",
        ),
        (
            "<table><tr><td>Fraction des salaires versés par l'employeur. Première "
            "tranche</td><td>au taux de {}</td></tr></table>",
            "Fraction des salaires versés par l'employeur. Première tranche | au taux de 4 %",
        ),
    ],
)
def test_span_is_a_line_or_a_table_row(body: str, span: str) -> None:
    (change,) = eligible_changes(
        article("A", body.format("3 %"), body.format("4 %")), fiscal_cids=NONE
    )

    assert change.new.span == span


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("Une seconde part, au plus égale à 20 % de ce surplus, compense les communes.",
         "Une première part, au plus égale à 27 % de ce surplus, compense les communes."),
        ("2° Une part égale à 20 % de ce surplus sert à compenser les communes.",
         "3° Une part égale à 27 % de ce surplus sert à compenser les communes."),
    ],
)  # fmt: skip
def test_pair_across_different_ordinals_is_dropped(old: str, new: str) -> None:
    assert excluded_at(article("A", old, new)) == "same ordinals in the sentence"


@pytest.mark.parametrize(
    ("old_bound", "new_bound", "clean"),
    [
        ("250 000 F", "250 000 F", True),
        ("250 000 F", "38 000 €", True),
        ("250 000 F", "45 000 €", False),
        ("250.100 F", "478.240 F", False),
    ],
)
def test_clean_change_leaves_the_other_amounts_alone(
    old_bound: str, new_bound: str, clean: bool
) -> None:
    body = "Le taux de {} frappe la fraction des revenus des ménages qui dépasse {} par part."

    (change, *_) = [
        c
        for c in eligible_changes(
            article("A", body.format("60 %", old_bound), body.format("56 %", new_bound)),
            fiscal_cids=NONE,
        )
        if c.old.unit is Unit.PERCENT
    ]

    assert is_clean(change) is clean


@pytest.mark.parametrize(
    ("old", "new", "kind"),
    [
        ("100 F", "15 €", "restated_in_euros"),
        ("35 000 F", "5 300 €", "restated_in_euros"),
        ("100 F", "16 €", "amount"),
        ("3 %", "4 %", "amount"),
        ("2 ans", "3 ans", "duration"),
        ("12 jours", "2 mois", "duration"),
    ],
)
def test_change_kind(old: str, new: str, kind: str) -> None:
    (change,) = eligible_changes(article("A", rate(old), rate(new)), fiscal_cids=NONE)

    assert change_kind(change) == kind


def test_amount_repeated_in_the_version_is_not_unique() -> None:
    other = "\nUne majoration de 3 % reste due par les autres redevables de la taxe."
    versions = article("A", rate("3 %") + other, rate("4 %") + other)

    assert excluded_at(versions) == "amount unique in both versions"


def test_both_sides_need_a_month_in_force() -> None:
    starts = (date(1990, 1, 1), date(2026, 7, 20))

    versions = article("A", rate("3 %"), rate("4 %"), starts=starts)

    assert excluded_at(versions) == "31 days in force on both sides"


def test_near_duplicate_passage_of_another_article() -> None:
    versions = [*article("A", rate("3 %"), rate("4 %")), *article("B", rate("9 %"))]

    steps = exclusion_table(versions, fiscal_cids=NONE)

    assert next(s for s in steps if s.name == "no near duplicate elsewhere").removed == 1


def test_passage_needs_eight_words_besides_the_amount() -> None:
    versions = article("A", "Le taux est fixé à 3 %.", "Le taux est fixé à 4 %.")

    assert excluded_at(versions) == "passage of usable length"


@pytest.fixture(scope="module")
def corpus() -> list[RawVersion]:
    return load_versions(Settings.load().data_dir)


def cgi(versions: list[RawVersion], num: str) -> list[RawVersion]:
    return [v for v in versions if v.num == num and v.code_id == CGI]


@pytest.mark.corpus
def test_article_39_f_is_excluded(corpus: list[RawVersion]) -> None:
    """Its body states a date condition, but it has a single version, so step 1 removes it."""
    versions = cgi(corpus, "39 F")

    assert "à compter du 1er janvier 1992" in versions[0].text
    assert excluded_at(versions) == "two winning versions"


@pytest.mark.corpus
def test_article_750_rate_of_2012_is_a_change(corpus: list[RawVersion]) -> None:
    changes: list[Change] = screen(cgi(corpus, "750"), fiscal_cids=NONE).replaced_changes

    assert ("1,10", "2,50", date(2012, 1, 1), True) in [
        (c.old.value, c.new.value, c.new.valid_from, c.adjacent) for c in changes
    ]


@pytest.mark.corpus
def test_article_1650_age_in_words_is_no_change(corpus: list[RawVersion]) -> None:
    versions = cgi(corpus, "1650")
    changes = screen(versions, fiscal_cids=NONE).replaced_changes

    assert any("vingt-cinq ans" in v.text for v in versions)
    assert any("25 ans" in v.text for v in versions)
    assert not [c for c in changes if (c.old.value, c.new.value) == ("vingt-cinq", "25")]
