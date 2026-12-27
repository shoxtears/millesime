from datetime import date

from abstain_fakes import ON, answered, claim, hit, outcome, passage, step

from millesime.abstain.features import features

LATER = date(2016, 1, 1)


def test_top_score_and_margin_are_over_distinct_articles():
    hits = (hit("A", 0.9), hit("A", 0.8, "V-A2"), hit("B", 0.6), hit("C", 0.1))

    found = features(outcome(answered(), hits=hits), outcome(answered()))

    assert found.top_score == 0.9
    assert found.margin == 0.9 - 0.6


def test_an_outcome_without_hits_scores_zero():
    found = features(outcome(None), outcome(None))

    assert (found.top_score, found.margin, found.agreement) == (0.0, 0.0, 0.0)
    assert found.violations == 0
    assert found.repaired is False
    assert found.date_confidence == 0.9


def test_a_single_article_has_its_whole_score_as_margin():
    found = features(outcome(hits=(hit("A", 0.7),)), outcome())

    assert (found.top_score, found.margin) == (0.7, 0.7)


def test_a_comparison_takes_the_lower_of_the_two_dates():
    hits = (hit("A", 0.9, "old"), hit("B", 0.7, "both"), hit("C", 0.4, "new"))
    steps = (
        step(
            "answer",
            passages=[passage("old", ON), passage("both", ON, LATER), passage("new", LATER)],
        ),
    )

    found = features(
        outcome(answered(), hits=hits, steps=steps, dates=(ON, LATER)), outcome(answered())
    )

    # ON: A 0.9 over B 0.7. LATER: B 0.7 over C 0.4.
    assert found.top_score == 0.7
    assert found.margin == 0.9 - 0.7


def test_an_article_fetched_by_number_carries_no_reranker_score():
    hits = (hit("A", 1.0, "looked"), hit("B", 0.6, "searched"), hit("C", 0.2, "other"))
    steps = (
        step("search", articles=["900"], found={ON.isoformat(): ["901 searched"]}),
        step("answer", passages=[passage("looked", ON, num="900")]),
    )

    found = features(outcome(answered(), hits=hits, steps=steps), outcome(answered()))

    assert (found.top_score, found.margin) == (0.6, 0.6 - 0.2)


def test_verifier_and_repair_are_read_from_the_run():
    repaired = outcome(answered(), violations=2, steps=(step("verify"), step("repair")))

    found = features(repaired, outcome(answered()))

    assert (found.violations, found.repaired) == (2, True)


def test_agreement_compares_amounts_dates_and_versions():
    first = outcome(answered(claim("12")))

    def agreement(second):
        return features(first, outcome(second)).agreement

    assert agreement(answered(claim("12,0", unit="pour cent"))) == 1.0
    assert agreement(answered(claim("15"))) == 0.0
    assert agreement(answered(claim("12", version_id="NEW900"))) == 0.0
    assert agreement(answered(claim("12", on=LATER))) == 0.0
    assert agreement(answered(claim("12"), claim("40", unit="€"))) == 0.0
    assert agreement(None) == 0.0
