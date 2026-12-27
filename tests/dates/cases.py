"""Hand-written questions with the date whose law each one asks about.

The parser settles the first groups on its own, words and all. `MODEL_CASES` are those it must
leave to the model, labelled with one rule: the law of the day of the operation asked about.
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


def _case(question: str, *found: tuple[str, str], kind: str = "point") -> Case:
    return Case(question, kind, tuple(d for d, _ in found), tuple(e for _, e in found))


def _compare(question: str, first: tuple[str, str], second: tuple[str, str]) -> Case:
    return _case(question, first, second, kind="compare")


def _point(question: str, day: str) -> Case:
    return Case(question, "point", (day,))


def _missing(question: str) -> Case:
    return Case(question, "missing")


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
    _case("Que prévoit l'article 1990 au 1er mai 2007 ?", ("2007-05-01", "1er mai 2007")),
    # Today, and nothing.
    _case("Quel est le taux de l'impôt aujourd'hui ?", ("2026-08-05", "aujourd'hui")),
    _case("Quel est le plafond actuellement ?", ("2026-08-05", "actuellement")),
    _case(
        "Quel est le barème en vigueur actuellement ?",
        ("2026-08-05", "en vigueur actuellement"),
    ),
    _case("Quel est le seuil à ce jour ?", ("2026-08-05", "à ce jour")),
    # Future.
    _case(
        "Quel sera le taux au 1er janvier 2028 ?", ("2028-01-01", "1er janvier 2028"), kind="future"
    ),
    _case("Quel barème en 2030 ?", ("2030-01-01", "en 2030"), kind="future"),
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
    # A duration that runs from an event.
    # The date describes the taxpayer or the property.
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
CONTEXT_CASES = _TIED


MODEL_CASES = (
    # No date to be had.
    _missing("Que prévoit l'article 2000 A du code général des impôts ?"),
    _missing("Que prévoit l'article 1990 ?"),
    _missing("Quel est le régime des associations de la loi du 1er juillet 1901 ?"),
    _missing("Quel est le taux de la taxe sur les salaires ?"),
    _missing("Quel plafond de 2000 euros s'applique aux dons ?"),
    _missing("Quel taux pour les logements achevés avant le 1er janvier 1990 ?"),
    _missing("Quel était le taux au moment de la réforme des retraites ?"),
    _missing("Quel était le taux au temps du franc ?"),
    _missing("Quel abattement trois mois après le mariage ?"),
    _missing("Quel taux la veille de l'entrée en vigueur de la loi du 29 décembre 2013 ?"),
    _missing("Une personne née le 5 mai 1950 a-t-elle droit à l'abattement ?"),
    _missing("D'après la réponse ministérielle du 5 mai 2010, quel est le taux ?"),
    _missing("Selon le rescrit du 8 juillet 2014, l'exonération s'applique-t-elle ?"),
    _missing("Le courrier de l'administration du 4 avril 2018 cite quel taux ?"),
    # A later operation without a date, beside a date that is not its own.
    _missing("Pour une revente dans les cinq ans de l'achat du 7 juin 2008, quel taux ?"),
    _missing("J'ai acheté ma maison le 3 mars 1990, quel abattement à la revente ?"),
    _missing("M. Roux a hérité d'un immeuble le 4 mai 2001 et le revend : quelle plus-value ?"),
    _missing("Bien détenu depuis le 12 juin 1998 : quel abattement pour durée de détention ?"),
    _missing("Contrat d'assurance-vie ouvert le 2 janvier 1997 : quelle imposition au rachat ?"),
    _missing("En 1995, mes parents m'ont donné un terrain ; quel impôt à la revente ?"),
    _missing("Mme Petit achète des parts le 3 avril 2003 : quelle taxation à la sortie ?"),
    _missing("Des actions reçues le 6 mars 2005, quel régime lors de leur transmission ?"),
    _missing("Plan d'épargne ouvert en mars 2012 : quels prélèvements au retrait ?"),
    _missing("Nous avons vendu le fonds reçu en 2004 : quel abattement ?"),
    _missing("Pour le contrat du 9 juin 2001, quelle imposition au rachat ?"),
    # The dated event is what is taxed.
    _point("Le 7 septembre 2009, j'ai touché une indemnité : est-elle imposable ?", "2009-09-07"),
    _point(
        "Le bail a été signé le 2 mai 2011 et la vente a eu lieu le 9 juin 2014 : quel taux "
        "pour la plus-value de la vente ?",
        "2014-06-09",
    ),
    _point(
        "Une donation a été faite en 2007 puis le donateur est mort en 2013 ; quel barème au "
        "moment de sa mort ?",
        "2013-01-01",
    ),
    _point(
        "Les parts acquises en 2004 ont été cédées à Noël 2016 : quelle imposition à la cession ?",
        "2016-12-25",
    ),
    _point(
        "Le délai de déclaration court à compter du décès du 4 mars 2010 : quel taux ?",
        "2010-03-04",
    ),
    # Computed days.
    _point(
        "M. Martin est décédé le 3 mars 2012. Quel taux s'appliquait six mois après son décès ?",
        "2012-09-03",
    ),
    _point("Quel était le taux l'an dernier ?", "2025-01-01"),
    _point("Quel était le plafond il y a trois ans ?", "2023-08-05"),
    Case("Quel sera le seuil l'année prochaine ?", "future", ("2027-01-01",)),
    _point(
        "La société clôture au 30 septembre ; pour l'exercice ouvert le 1er octobre 2015, quel "
        "taux à la clôture, un an plus tard moins un jour ?",
        "2016-09-30",
    ),
    _point(
        "Un décès survient le 20 janvier 2015. Quel abattement l'année suivante ?", "2016-01-01"
    ),
    _point("Quel était le taux le mois dernier ?", "2026-07-01"),
    _point("Quel droit s'appliquait à la Saint-Sylvestre 2009 ?", "2009-12-31"),
    _point("Quel taux au dernier mois de 2012 ?", "2012-12-01"),
    _point(
        "Quel taux au terme du délai de six mois à compter du décès du 4 mars 2010 ?", "2010-09-04"
    ),
    _point("Quel taux au 4 mars 2010 majoré de six mois ?", "2010-09-04"),
    Case(
        "Le contribuable a vendu en mai 2010 et racheté en juin 2012. Comment le taux a-t-il "
        "varié entre ces deux opérations ?",
        "compare",
        ("2010-05-01", "2012-06-01"),
    ),
    # Written after the prompt was final and first run unseen (reports/dates.json).
    # Dated operations.
    _point(
        "Une SARL a distribué des dividendes le 14 avril 2016 ; quelle contribution était due "
        "sur cette distribution ?",
        "2016-04-14",
    ),
    _point(
        "Notre entreprise a immatriculé un véhicule de tourisme le 22 septembre 2019. À combien "
        "s'élevait le malus pour cette immatriculation ?",
        "2019-09-22",
    ),
    _point(
        "Une livraison de matériaux a été facturée et effectuée le 8 janvier 2013 : quel taux "
        "de TVA lui appliquer ?",
        "2013-01-08",
    ),
    _point(
        "Héritière de ma tante, morte le 30 novembre 2007, je voudrais connaître le tarif des "
        "droits qui s'appliquait à sa succession.",
        "2007-11-30",
    ),
    _point(
        "Ayant gagné au Loto le 13 mars 2015, devais-je quelque chose au fisc sur ce gain ?",
        "2015-03-13",
    ),
    _point(
        "Le fonds de commerce a changé de mains le 2 février 2011. Combien l'acquéreur a-t-il "
        "dû payer au titre des droits de mutation ?",
        "2011-02-02",
    ),
    _point(
        "Pour la paie versée en juillet 2004, comment se calculait la taxe sur les salaires ?",
        "2004-07-01",
    ),
    _point(
        "Lors de l'augmentation de capital réalisée le 19 mai 2005, quel droit "
        "d'enregistrement la société devait-elle acquitter ?",
        "2005-05-19",
    ),
    _point(
        "Un particulier importe une oeuvre d'art, dédouanée le 6 octobre 2017 : quelle TVA à "
        "l'importation a-t-il supportée ?",
        "2017-10-06",
    ),
    _point(
        "J'ai cédé mes actions cotées le 27 août 2012 avec un gain : comment ce gain était-il "
        "imposé ?",
        "2012-08-27",
    ),
    _point(
        "Feu M. Aubry, disparu le 17 juin 2001, laissait deux enfants. Quel abattement chacun "
        "pouvait-il déduire ?",
        "2001-06-17",
    ),
    _point(
        "Pour l'impôt sur la fortune établi au 1er janvier 2008, quel était le seuil "
        "d'assujettissement ?",
        "2008-01-01",
    ),
    _point(
        "Un dentiste a encaissé en 2014 des honoraires : quelle limite permettait alors de "
        "relever du régime micro pour ces recettes ?",
        "2014-01-01",
    ),
    _point(
        "La mairie nous réclame la taxe d'aménagement pour le permis délivré le 5 avril 2018 ; "
        "quel tarif au mètre carré valait à cette délivrance ?",
        "2018-04-05",
    ),
    _point(
        "Une indemnité de licenciement m'a été réglée le 30 janvier 2010 : dans quelle mesure "
        "était-elle exonérée ?",
        "2010-01-30",
    ),
    _point(
        "Quelle retenue à la source frappait les redevances payées à une société étrangère le "
        "12 décembre 2006 ?",
        "2006-12-12",
    ),
    _point(
        "Nos panneaux solaires ont été posés et réglés le 4 juin 2009 : ces travaux ouvraient-ils "
        "droit à un crédit d'impôt ?",
        "2009-06-04",
    ),
    _point(
        "En 2003, quelle était la réduction accordée pour les cotisations versées aux syndicats ?",
        "2003-01-01",
    ),
    _point(
        "La société a abandonné une créance envers sa filiale le 9 septembre 2002 : cette perte "
        "était-elle déductible ?",
        "2002-09-09",
    ),
    _point(
        "Le don manuel que mon grand-père m'a fait le 24 décembre 2019 : quelle somme était "
        "exonérée ?",
        "2019-12-24",
    ),
    # Calculations.
    _point(
        "La déclaration devait être déposée trente jours après l'assemblée du 2 mars 2011 ; "
        "quelle pénalité prévoyait la loi à cette échéance ?",
        "2011-04-01",
    ),
    _point("Que disait le texte sur la TVA deux mois avant le 15 juillet 2012 ?", "2012-05-15"),
    _point("Quel était le barème de la redevance audiovisuelle il y a dix ans ?", "2016-08-05"),
    _point(
        "Quel plafond de versement valait l'année précédente, pour la taxe d'apprentissage ?",
        "2025-01-01",
    ),
    _point(
        "Le contrôle porte sur la veille du 1er avril 2000 : quel taux d'intérêt de retard ?",
        "2000-03-31",
    ),
    _point(
        "Le gérant a été nommé le 10 octobre 2013. Quel régime de rémunération était en vigueur "
        "un an et demi plus tard, soit dix-huit mois après cette nomination ?",
        "2015-04-10",
    ),
    _point(
        "À la clôture du deuxième trimestre 2016, quel était le tarif de la taxe sur les "
        "surfaces commerciales ?",
        "2016-06-30",
    ),
    Case("Quel sera le montant du timbre fiscal dans deux ans ?", "future", ("2028-08-05",)),
    _point(
        "Le jugement de divorce date du 3 juillet 2015 ; quel était le droit de partage trois "
        "semaines après ce jugement ?",
        "2015-07-24",
    ),
    _point("Quel abattement sur les successions s'appliquait à Noël 2004 ?", "2004-12-25"),
    # Comparisons.
    Case(
        "La taxe de séjour a-t-elle augmenté entre juin 2015 et juin 2019 ?",
        "compare",
        ("2015-06-01", "2019-06-01"),
    ),
    Case(
        "Mettez en regard le plafond du PEA au 1er janvier 2012 et celui au 1er janvier 2020.",
        "compare",
        ("2012-01-01", "2020-01-01"),
    ),
    Case(
        "Deux ventes d'un terrain, l'une le 4 mai 2006, l'autre le 7 mai 2016 : le taux de la "
        "taxe communale différait-il d'une vente à l'autre ?",
        "compare",
        ("2006-05-04", "2016-05-07"),
    ),
    Case(
        "Qu'est-ce qui distingue le régime des frais de repas en 2009 de celui d'aujourd'hui ?",
        "compare",
        ("2009-01-01", "2026-08-05"),
    ),
    Case(
        "Pour les revenus de 2011 puis ceux de 2013, comment a bougé la tranche supérieure ?",
        "compare",
        ("2011-12-31", "2013-12-31"),
    ),
    # Undated operations beside a date that is not theirs.
    _missing(
        "Nous exploitons un hôtel ouvert le 6 avril 2007 et songeons à le céder : quelle "
        "taxation de la plus-value ?"
    ),
    _missing("Mon PEA a été souscrit le 15 janvier 2014. Si je le clôture, que vais-je payer ?"),
    _missing("La circulaire du 11 juin 2009 est-elle toujours à retenir pour calculer la base ?"),
    _missing(
        "Grand-mère a fait bâtir ce chalet en 1976 ; je compte le donner à mon fils. Quels droits ?"
    ),
    _missing(
        "Une SCI constituée le 3 octobre 2001 envisage de passer à l'impôt sur les sociétés : "
        "quelles conséquences fiscales ?"
    ),
    _missing(
        "Salarié depuis le 1er septembre 2010, je pars en retraite : mon indemnité de départ "
        "sera-t-elle imposée ?"
    ),
    _missing(
        "Les époux se sont mariés le 12 juin 1993 et veulent divorcer : quel droit de partage ?"
    ),
    _missing(
        "Le brevet déposé le 8 mars 2005 va être concédé à un tiers : comment les redevances "
        "seront-elles taxées ?"
    ),
    _missing(
        "Mes stock-options m'ont été attribuées en mai 2008 ; quelle imposition quand je "
        "lèverai l'option ?"
    ),
    _missing("Sur la base du formulaire daté du 2 février 2017, quelle case faut-il remplir ?"),
    _missing(
        "Les vignes plantées en 1998 passeront à mes enfants à mon décès : quelle exonération ?"
    ),
    _missing(
        "La convention collective du 14 mars 1966 prévoit une prime ; est-elle soumise à l'impôt ?"
    ),
    _missing(
        "Un navire acheté le 29 juillet 2004 sera revendu à l'étranger : la TVA "
        "s'appliquera-t-elle ?"
    ),
    _missing(
        "Après avoir adopté le plan comptable le 7 janvier 2002, la société veut provisionner "
        "un litige : est-ce déductible ?"
    ),
    _missing(
        "Titulaire d'un bail emphytéotique signé en 1987, je souhaite y mettre fin : quels "
        "droits seront dus ?"
    ),
    # From the dev questions.
    _missing(
        "Pouvez-vous m'indiquer dans quelle limite le conseil d'administration de "
        "l'établissement public foncier du Nord - Pas-de-Calais peut arrêter, pour l'année "
        "suivante, le montant de la taxe spéciale d'équipement perçue au profit de cet "
        "établissement ?"
    ),
    _point(
        "Cinq ans après la signature de l'acte, intervenue le 25 avril 1994, quel taux de droit "
        "supplémentaire l'acquéreur d'un bien cédé par une SAFER, ou ses ayants cause, doit-il se "
        "voir appliquer, en plus du rappel des droits et taxes exonérés, lorsque l'engagement "
        "auquel était subordonnée l'exonération n'est pas respecté, selon le texte ?",
        "1999-04-25",
    ),
)

# Two careful readers could date these differently, so they carry no label. The parser must
# still not settle them by itself.
UNLABELLED = (
    "Pour une cession intervenue dans les deux ans suivant le décès survenu le 3 mai 2010, "
    "quelle exonération ?",
    "Quelle règle pour les sociétés constituées en 2004 ?",
    "M. Durand est décédé le 3 mars 2012. Quel délai six mois après son décès ?",
    "Quel taux au premier jour de l'exercice clos en mars 2004 ?",
    "Quel barème au milieu de l'année 2015 ?",
    "Quel taux avant la cession du 4 mars 2010 ?",
    "Quel taux après le décès du 4 mars 2010 ?",
    "Décès du 4 mars 2010 : quel taux à l'expiration du délai de déclaration ?",
    "Quel droit pendant les trois années suivant le 1er juillet 2011 ?",
    "Une société créée le 12 mars 2004 peut-elle bénéficier de l'exonération ?",
    "Un immeuble acquis le 8 avril 1999 ouvre-t-il droit à la déduction ?",
    "Pour un logement achevé en 1989, quelle exonération de taxe foncière ?",
    "Un salarié embauché le 2 septembre 2014 ouvre-t-il droit à l'aide ?",
    "La date de création de l'entreprise est le 3 juin 2012 : quel dispositif ?",
    "Mon bail date du 3 mars 2006, quel loyer est déductible ?",
)

CASES = PARSER_CASES + REVIEW_CASES + CONTEXT_CASES + MODEL_CASES
