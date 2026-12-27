"""Hand-written questions with the date whose law each one asks about.

`model` is the reply recorded for a question the parser cannot settle; a case without one must
never reach the model.
"""

from dataclasses import dataclass
from datetime import date

TODAY = date(2026, 8, 5)


@dataclass(frozen=True)
class Case:
    question: str
    kind: str
    dates: tuple[str, ...] = ()
    evidence: tuple[str, ...] = ()
    model: dict[str, object] | None = None


def _case(question: str, *found: tuple[str, str], kind: str = "point") -> Case:
    return Case(question, kind, tuple(d for d, _ in found), tuple(e for _, e in found))


def _compare(question: str, first: tuple[str, str], second: tuple[str, str]) -> Case:
    return _case(question, first, second, kind="compare")


def _missing(question: str) -> Case:
    return Case(question, "missing")


def _model(question: str, *found: tuple[str, str], kind: str = "point") -> Case:
    """A case whose recorded reply is right."""
    # The model is not asked to say "future": that depends on the caller's today.
    reply = _said(*found, kind="compare" if kind == "compare" else "point")
    case = _case(question, *found, kind=kind)
    return Case(case.question, case.kind, case.dates, case.evidence, reply)


def _rejected(question: str, reply: dict[str, object]) -> Case:
    """A case whose recorded reply must not be believed."""
    return Case(question, "missing", model=reply)


def _said(*found: tuple[str, str], kind: str = "point") -> dict[str, object]:
    return {"kind": kind, "dates": [{"date": d, "words": words} for d, words in found]}


PARSER_CASES = (
    # Exact dates.
    _case(
        "Quel était le taux de l'impôt sur les sociétés au 1er janvier 2017 ?",
        ("2017-01-01", "1er janvier 2017"),
    ),
    _case("Quel abattement s'appliquait le 1/1/2017 ?", ("2017-01-01", "1/1/2017")),
    _case("Quel était le plafond au 01.01.2017 ?", ("2017-01-01", "01.01.2017")),
    _case("Taux de TVA applicable au 2017-01-01 ?", ("2017-01-01", "2017-01-01")),
    _case(
        "Quel seuil à la date du 3\u00a0mars\u00a02012 ?", ("2012-03-03", "3\u00a0mars\u00a02012")
    ),
    _case("QUEL TAUX AU 15 AOÛT 2004 ?", ("2004-08-15", "15 AOÛT 2004")),
    _case("Quel était le barème au 29 fevrier 2008 ?", ("2008-02-29", "29 fevrier 2008")),
    # Month and year, year alone.
    _case("Quel était le taux en mars 2015 ?", ("2015-03-01", "mars 2015")),
    _case("Quelle réduction d'impôt en décembre 1999 ?", ("1999-12-01", "décembre 1999")),
    _case("Quel était le taux en 2016 ?", ("2016-01-01", "en 2016")),
    _case(
        "Au titre de l'année 2018, quel est le plafond de la décote ?",
        ("2018-01-01", "Au titre de l'année 2018"),
    ),
    _case("Comment sont imposés les revenus de 2018 ?", ("2018-12-31", "revenus de 2018")),
    _case(
        "Pour l'année 2005, quel est le montant de la déduction ?", ("2005-01-01", "l'année 2005")
    ),
    _case("Au titre des revenus 2018, quel barème ?", ("2018-12-31", "Au titre des revenus 2018")),
    _case(
        "Quel barème pour les revenus perçus en 2018 ?", ("2018-12-31", "revenus perçus en 2018")
    ),
    _case(
        "Comment se fait l'imposition des revenus de l'année 2018 ?",
        ("2018-12-31", "revenus de l'année 2018"),
    ),
    _compare(
        "Comparez le barème des revenus de 2017 et 2018.",
        ("2017-12-31", "revenus de 2017"),
        ("2018-12-31", "2018"),
    ),
    # Accounting periods.
    _case(
        "Pour un exercice clos le 30 juin 2019, quel est le taux réduit ?",
        ("2019-06-30", "30 juin 2019"),
    ),
    _case(
        "Quel taux au dernier jour de l'exercice clos en mars 2004 ?",
        ("2004-03-31", "dernier jour de l'exercice clos en mars 2004"),
    ),
    _case("Quel plafond pour l'exercice clos en 2011 ?", ("2011-12-31", "exercice clos en 2011")),
    # Offsets.
    _case(
        "Quel droit s'appliquait trois mois après le 12 avril 2009 ?",
        ("2009-07-12", "trois mois après le 12 avril 2009"),
    ),
    _case(
        "Quel taux quinze jours avant le 10 mai 2013 ?",
        ("2013-04-25", "quinze jours avant le 10 mai 2013"),
    ),
    _case(
        "Quelle règle un an après le 29 février 2012 ?",
        ("2013-02-28", "un an après le 29 février 2012"),
    ),
    _case("Quel taux 1 mois après le 31/01/2015 ?", ("2015-02-28", "1 mois après le 31/01/2015")),
    _case(
        "Quel était le seuil deux semaines après le 1er septembre 2010 ?",
        ("2010-09-15", "deux semaines après le 1er septembre 2010"),
    ),
    _case(
        "Quel abattement à la veille du 1er janvier 2013 ?",
        ("2012-12-31", "veille du 1er janvier 2013"),
    ),
    _case(
        "Quel tarif le lendemain du 28 février 2016 ?",
        ("2016-02-29", "lendemain du 28 février 2016"),
    ),
    _case(
        "L'acte a été signé le 14 juin 2008. Quel droit d'enregistrement six mois plus tard ?",
        ("2008-12-14", "14 juin 2008. Quel droit d'enregistrement six mois plus tard"),
    ),
    _case(
        "Pour une cession intervenue dans les deux ans suivant le décès survenu le 3 mai 2010, "
        "quelle exonération ?",
        ("2010-05-03", "3 mai 2010"),
    ),
    # Ends of periods.
    _case("Quel était le barème fin 2012 ?", ("2012-12-31", "fin 2012")),
    _case("Quel taux à la fin de l'année 2014 ?", ("2014-12-31", "fin de l'année 2014")),
    _case(
        "Quel plafond à la fin du premier trimestre 1998 ?",
        ("1998-03-31", "fin du premier trimestre 1998"),
    ),
    _case("Quel était le seuil fin février 2016 ?", ("2016-02-29", "fin février 2016")),
    _case("Quelle règle au début de 2009 ?", ("2009-01-01", "début de 2009")),
    _compare(
        "Comment a évolué le taux entre le 1er janvier 2010 et le 31 décembre de la même année ?",
        ("2010-01-01", "1er janvier 2010"),
        ("2010-12-31", "31 décembre de la même année"),
    ),
    _case(
        "Quel était le taux avant la loi du 28 décembre 2018 ?",
        ("2018-12-27", "avant la loi du 28 décembre 2018"),
    ),
    _case(
        "Quel était le plafond applicable avant le 1er janvier 2011 ?",
        ("2010-12-31", "avant le 1er janvier 2011"),
    ),
    # Two dates.
    _compare(
        "Quelle différence de taux entre le 1er mars 2012 et le 1er mars 2015 ?",
        ("2012-03-01", "1er mars 2012"),
        ("2015-03-01", "1er mars 2015"),
    ),
    _compare(
        "Quel était le plafond au 1er janvier 2014, puis au 1er janvier 2017 ?",
        ("2014-01-01", "1er janvier 2014"),
        ("2017-01-01", "1er janvier 2017"),
    ),
    _compare(
        "Le taux au 30/06/2019 a-t-il changé par rapport au 30/06/2009 ?",
        ("2019-06-30", "30/06/2019"),
        ("2009-06-30", "30/06/2009"),
    ),
    _compare(
        "Comparez l'abattement en 2011 et en 2013.",
        ("2011-01-01", "en 2011"),
        ("2013-01-01", "en 2013"),
    ),
    _compare(
        "Qu'est-ce qui a changé entre 2015 et 2018 pour ce crédit d'impôt ?",
        ("2015-01-01", "entre 2015"),
        ("2018-01-01", "2018"),
    ),
    _compare(
        "Quel est le taux actuellement par rapport à 2012 ?",
        ("2026-08-05", "actuellement"),
        ("2012-01-01", "à 2012"),
    ),
    # Events that carry the date.
    _case("Pour un décès survenu le 3 mars 2012, quel abattement ?", ("2012-03-03", "3 mars 2012")),
    _case("Un acte signé le 7 juillet 2006 : quel droit ?", ("2006-07-07", "7 juillet 2006")),
    _case("Pour une cession du 2 février 2014, quel taux ?", ("2014-02-02", "2 février 2014")),
    _case(
        "Un bail conclu le 11 novembre 2003 ouvre-t-il droit à la réduction ?",
        ("2003-11-11", "11 novembre 2003"),
    ),
    # Dates that are not the date of the law.
    _case(
        "Une association régie par la loi du 1er juillet 1901 était-elle exonérée en 2009 ?",
        ("2009-01-01", "en 2009"),
    ),
    _case(
        "Selon le décret n° 54-1028 du 12 octobre 1954, quel taux au 5 mai 2000 ?",
        ("2000-05-05", "5 mai 2000"),
    ),
    _case(
        "L'ordonnance du 2 février 1945 est citée ; quelle règle au 1er avril 2003 ?",
        ("2003-04-01", "1er avril 2003"),
    ),
    _case(
        "Pour les gisements mis en exploitation avant le 1er janvier 1992, quel taux de "
        "redevance en 2001 ?",
        ("2001-01-01", "en 2001"),
    ),
    _case(
        "Un prêt conclu avant le 1er octobre 2011 ouvre-t-il droit au crédit d'impôt au "
        "15 juin 2015 ?",
        ("2015-06-15", "15 juin 2015"),
    ),
    _case(
        "Nous sommes le 10 janvier 2024. Pour un décès survenu le 8 août 2006, quel abattement ?",
        ("2006-08-08", "8 août 2006"),
    ),
    _case(
        "Le dossier est examiné le 3 avril 2022 ; la cession du 9 septembre 2016 relève de quel "
        "taux ?",
        ("2016-09-09", "9 septembre 2016"),
    ),
    _case(
        "Pour un décès survenu le 8 août 2006, quel abattement calcule-t-on aujourd'hui ?",
        ("2006-08-08", "8 août 2006"),
    ),
    _case(
        "Une personne née le 5 mai 1950 a-t-elle droit à l'abattement aujourd'hui ?",
        ("2026-08-05", "aujourd'hui"),
    ),
    _case("Quel taux en 2010 pour les sociétés constituées en 2004 ?", ("2010-01-01", "en 2010")),
    _case(
        "Pour les entreprises créées en 2004, quelle exonération au 1er mars 2009 ?",
        ("2009-03-01", "1er mars 2009"),
    ),
    _case(
        "Les immeubles achevés en 1989 sont-ils exonérés aujourd'hui ?",
        ("2026-08-05", "aujourd'hui"),
    ),
    _case(
        "Une société créée le 4 avril 2001 demande le régime au titre de son exercice clos le "
        "31 décembre 2007 : quelles conditions ?",
        ("2007-12-31", "31 décembre 2007"),
    ),
    _case("Quelle règle pour les sociétés constituées en 2004 ?", ("2004-01-01", "en 2004")),
    _case("Que prévoit l'article 1990 au 1er mai 2007 ?", ("2007-05-01", "1er mai 2007")),
    _missing("Que prévoit l'article 2000 A du code général des impôts ?"),
    _missing("Que prévoit l'article 1990 ?"),
    _missing("Quel est le régime des associations de la loi du 1er juillet 1901 ?"),
    # Today, and nothing.
    _case("Quel est le taux de l'impôt aujourd'hui ?", ("2026-08-05", "aujourd'hui")),
    _case("Quel est le plafond actuellement ?", ("2026-08-05", "actuellement")),
    _case(
        "Quel est le barème en vigueur actuellement ?",
        ("2026-08-05", "en vigueur actuellement"),
    ),
    _case("Quel est le seuil à ce jour ?", ("2026-08-05", "à ce jour")),
    _missing("Quel est le taux de la taxe sur les salaires ?"),
    _missing("Quel plafond de 2000 euros s'applique aux dons ?"),
    # Future.
    _case(
        "Quel sera le taux au 1er janvier 2028 ?", ("2028-01-01", "1er janvier 2028"), kind="future"
    ),
    _case("Quel barème en 2030 ?", ("2030-01-01", "en 2030"), kind="future"),
)


MODEL_CASES = (
    _model(
        "M. Martin est décédé le 3 mars 2012. Quel délai de déclaration six mois après son décès ?",
        ("2012-09-03", "décédé le 3 mars 2012. Quel délai de déclaration six mois après son décès"),
    ),
    _model("Quel était le taux l'an dernier ?", ("2025-01-01", "l'an dernier")),
    _model("Quel était le plafond il y a trois ans ?", ("2023-08-05", "il y a trois ans")),
    _model(
        "Quel sera le seuil l'année prochaine ?", ("2027-01-01", "l'année prochaine"), kind="future"
    ),
    _model(
        "Le bail a été signé le 2 mai 2011 et la vente a eu lieu le 9 juin 2014 : quel taux "
        "pour la plus-value de la vente ?",
        ("2014-06-09", "la vente a eu lieu le 9 juin 2014"),
    ),
    _rejected(
        "Quel taux pour les logements achevés avant le 1er janvier 1990 ?",
        _said(kind="missing"),
    ),
    _model(
        "Une donation a été faite en 2007 puis le donateur est mort en 2013 ; quel barème au "
        "moment de sa mort ?",
        ("2013-01-01", "mort en 2013"),
    ),
    _model(
        "La société clôture au 30 septembre ; pour l'exercice ouvert le 1er octobre 2015, quel "
        "taux à la clôture, un an plus tard moins un jour ?",
        (
            "2016-09-30",
            "l'exercice ouvert le 1er octobre 2015, quel taux à la clôture, "
            "un an plus tard moins un jour",
        ),
    ),
    _model(
        "Le contribuable a vendu en mai 2010 et racheté en juin 2012. Comment le taux a-t-il "
        "varié entre ces deux opérations ?",
        ("2010-05-01", "vendu en mai 2010"),
        ("2012-06-01", "racheté en juin 2012"),
        kind="compare",
    ),
    _model(
        "Un décès survient le 20 janvier 2015. Quel abattement l'année suivante ?",
        ("2016-01-01", "20 janvier 2015. Quel abattement l'année suivante"),
    ),
    _model("Quel était le taux le mois dernier ?", ("2026-07-01", "le mois dernier")),
    _model(
        "Quel droit s'appliquait à la Saint-Sylvestre 2009 ?",
        ("2009-12-31", "Saint-Sylvestre 2009"),
    ),
    _model(
        "Les parts acquises en 2004 ont été cédées à Noël 2016 : quelle imposition à la cession ?",
        ("2016-12-25", "cédées à Noël 2016"),
    ),
    _rejected(
        "Quel était le taux au moment de la réforme des retraites ?",
        _said(("2010-11-09", "réforme des retraites")),
    ),
    _rejected(
        "Quel était le taux au temps du franc ?",
        _said(("1999-01-01", "avant l'euro")),
    ),
    _rejected(
        "Quel abattement trois mois après le mariage ?",
        _said(("2015-04-01", "trois mois après le mariage")),
    ),
    _rejected(
        "M. Durand est décédé le 3 mars 2012. Quel délai six mois après son décès ?",
        _said(("2012-10-15", "décédé le 3 mars 2012. Quel délai six mois après son décès")),
    ),
)


CASES = PARSER_CASES + MODEL_CASES
