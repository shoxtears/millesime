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
    _missing(
        "Pour une cession intervenue dans les deux ans suivant le décès survenu le 3 mai 2010, "
        "quelle exonération ?"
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
        ("2026-08-05", "aujourd'hui"),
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
    _missing("Quelle règle pour les sociétés constituées en 2004 ?"),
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


def _today(question: str, words: str) -> Case:
    return _case(question, ("2026-08-05", words))


# Added after review: readings that used to come out wrong with high confidence.
REVIEW_CASES = (
    # First and last days of periods.
    _case(
        "Quel taux au dernier jour du premier trimestre 1998 ?",
        ("1998-03-31", "dernier jour du premier trimestre 1998"),
    ),
    _case(
        "Quel barème au dernier jour du mois d'avril 2010 ?",
        ("2010-04-30", "dernier jour du mois d'avril 2010"),
    ),
    _case(
        "Quel seuil à la fin du mois de février 2015 ?",
        ("2015-02-28", "fin du mois de février 2015"),
    ),
    _case(
        "Quel taux au premier jour du deuxième semestre 2007 ?",
        ("2007-07-01", "premier jour du deuxième semestre 2007"),
    ),
    _case(
        "Quel plafond au début du mois d'octobre 2003 ?",
        ("2003-10-01", "début du mois d'octobre 2003"),
    ),
    _case(
        "Quel taux au dernier jour de l'année civile 2009 ?",
        ("2009-12-31", "dernier jour de l'année civile 2009"),
    ),
    _case(
        "Quelle règle au terme de l'exercice clos au cours de 2011 ?",
        ("2011-12-31", "terme de l'exercice clos au cours de 2011"),
    ),
    _case(
        "Quel taux au dernier jour de l'exercice clos le 30 juin 2012 ?",
        ("2012-06-30", "30 juin 2012"),
    ),
    _missing("Quel taux au premier jour de l'exercice clos en mars 2004 ?"),
    _missing("Quel taux au dernier mois de 2012 ?"),
    _missing("Quel barème au milieu de l'année 2015 ?"),
    # An explicit present against the date of an event.
    _today(
        "Pour un bail conclu le 3 mars 1990, quel est le taux actuellement en vigueur ?",
        "actuellement",
    ),
    _today("Un contrat signé le 2 mai 2001 : quelle taxe est due aujourd'hui ?", "aujourd'hui"),
    _today("Mariage célébré le 9 juin 1998 : quel régime à ce jour ?", "à ce jour"),
    _today("Cession du 4 mars 2010 : quel taux est en vigueur à présent ?", "à présent"),
    # A modifier that applies through the event.
    _case(
        "Quel abattement à la veille de la cession du 4 mars 2010 ?",
        ("2010-03-03", "veille de la cession du 4 mars 2010"),
    ),
    _case(
        "Quel droit le lendemain de la signature intervenue le 31 mai 2013 ?",
        ("2013-06-01", "lendemain de la signature intervenue le 31 mai 2013"),
    ),
    _missing("Quel taux la veille de l'entrée en vigueur de la loi du 29 décembre 2013 ?"),
    _missing("Quel taux avant la cession du 4 mars 2010 ?"),
    _missing("Quel taux après le décès du 4 mars 2010 ?"),
    # A duration that runs from an event.
    _missing("Quel taux au terme du délai de six mois à compter du décès du 4 mars 2010 ?"),
    _missing("Le délai de déclaration court à compter du décès du 4 mars 2010 : quel taux ?"),
    _missing("Décès du 4 mars 2010 : quel taux à l'expiration du délai de déclaration ?"),
    _missing("Pour une revente dans les cinq ans de l'achat du 7 juin 2008, quel taux ?"),
    _missing("Quel droit pendant les trois années suivant le 1er juillet 2011 ?"),
    _missing("Quel taux au 4 mars 2010 majoré de six mois ?"),
    # The date describes the taxpayer or the property.
    _missing("Une société créée le 12 mars 2004 peut-elle bénéficier de l'exonération ?"),
    _missing("Une personne née le 5 mai 1950 a-t-elle droit à l'abattement ?"),
    _missing("Un immeuble acquis le 8 avril 1999 ouvre-t-il droit à la déduction ?"),
    _missing("Pour un logement achevé en 1989, quelle exonération de taxe foncière ?"),
    _missing("Un salarié embauché le 2 septembre 2014 ouvre-t-il droit à l'aide ?"),
    _missing("La date de création de l'entreprise est le 3 juin 2012 : quel dispositif ?"),
    # Controls that must stay certain.
    _case(
        "Quel abattement pour un contribuable de plus de 65 ans au 1er mai 2011 ?",
        ("2011-05-01", "1er mai 2011"),
    ),
    _case("Nous sommes aujourd'hui le 3 mai 2020. Quel taux ?", ("2020-05-03", "3 mai 2020")),
    _case("Quel taux au mois de mars 2015 ?", ("2015-03-01", "mars 2015")),
    _case(
        "Quel abattement pour un donateur âgé de 70 ans au 3 mars 2009 ?",
        ("2009-03-03", "3 mars 2009"),
    ),
    _case(
        "Quel délai de déclaration pour un décès survenu le 3 mars 2012 ?",
        ("2012-03-03", "3 mars 2012"),
    ),
)


# Added after a second review: only a date in a context that fixes the law is trusted.
_TIED = (
    _case(
        "Pour l'imposition des revenus de 1993, d'après le texte en vigueur au 27 octobre 1995, "
        "quel est le plafond ?",
        ("1995-10-27", "27 octobre 1995"),
    ),
    _case("Quel était le montant du plafond au 4 mars 2010 ?", ("2010-03-04", "4 mars 2010")),
    _case(
        "D'après le texte en vigueur le 2 mai 2011, quel est le seuil ?",
        ("2011-05-02", "2 mai 2011"),
    ),
    _case("Quel est le régime applicable au 7 juin 2008 ?", ("2008-06-07", "7 juin 2008")),
    _case(
        "À compter du 1er janvier 2015, quel est le taux de la taxe ?",
        ("2015-01-01", "1er janvier 2015"),
    ),
    _case(
        "Pour un exercice ouvert le 1er octobre 2012, quel est le taux ?",
        ("2012-10-01", "1er octobre 2012"),
    ),
    _case("Quel barème pour les revenus de 2014 ?", ("2014-12-31", "revenus de 2014")),
    _case(
        "Succession ouverte le 9 avril 2007 : quel est le tarif ?", ("2007-04-09", "9 avril 2007")
    ),
    _case(
        "Une personne décédée le 5 juin 2013 : quels droits sont dus ?",
        ("2013-06-05", "5 juin 2013"),
    ),
    _case(
        "Pour une donation du 8 février 2016, quel est l'abattement ?",
        ("2016-02-08", "8 février 2016"),
    ),
    _case("Quel droit pour une vente du 3 mai 2004 ?", ("2004-05-03", "3 mai 2004")),
    _case("En 2013, quel était le plafond de la réduction ?", ("2013-01-01", "En 2013")),
    _case("Quel était le seuil de la franchise fin 2009 ?", ("2009-12-31", "fin 2009")),
    _case("Au 15 mars 2002, que prévoit l'article 150 U ?", ("2002-03-15", "15 mars 2002")),
    _compare(
        "Quel était le taux au 4 mars 2010, puis deux ans plus tard ?",
        ("2010-03-04", "4 mars 2010"),
        ("2012-03-04", "deux ans plus tard"),
    ),
    _compare(
        "Quel était le plafond au 1er mars 2006 et au 1er mars 2009 ?",
        ("2006-03-01", "1er mars 2006"),
        ("2009-03-01", "1er mars 2009"),
    ),
)
_UNTIED = (
    _missing("J'ai acheté ma maison le 3 mars 1990, quel abattement à la revente ?"),
    _missing("M. Roux a hérité d'un immeuble le 4 mai 2001 et le revend : quelle plus-value ?"),
    _missing("Bien détenu depuis le 12 juin 1998 : quel abattement pour durée de détention ?"),
    _missing("Contrat d'assurance-vie ouvert le 2 janvier 1997 : quelle imposition au rachat ?"),
    _missing("D'après la réponse ministérielle du 5 mai 2010, quel est le taux ?"),
    _missing("Selon le rescrit du 8 juillet 2014, l'exonération s'applique-t-elle ?"),
    _missing("En 1995, mes parents m'ont donné un terrain ; quel impôt à la revente ?"),
    _missing("Mme Petit achète des parts le 3 avril 2003 : quelle taxation à la sortie ?"),
    _missing("Des actions reçues le 6 mars 2005, quel régime lors de leur transmission ?"),
    _missing("Le 7 septembre 2009, j'ai touché une indemnité : est-elle imposable ?"),
    _missing("Le courrier de l'administration du 4 avril 2018 cite quel taux ?"),
    _missing("Plan d'épargne ouvert en mars 2012 : quels prélèvements au retrait ?"),
    _missing("Mon bail date du 3 mars 2006, quel loyer est déductible ?"),
    _missing("Nous avons vendu le fonds reçu en 2004 : quel abattement ?"),
    _missing("Pour le contrat du 9 juin 2001, quelle imposition au rachat ?"),
)
CONTEXT_CASES = _TIED + _UNTIED


CASES = PARSER_CASES + MODEL_CASES + REVIEW_CASES + CONTEXT_CASES
