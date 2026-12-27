"""A quote taken from a chunk of a real article, scored against the text the scorer is given."""

import pytest

from millesime.article_text import article_lines, article_text
from millesime.config import Settings
from millesime.data.corpus import load_versions
from millesime.evals.cases import ClaimJudgement, Period, VersionFacts, score_question
from millesime.quantities import Unit
from millesime.schema import Answer, Claim, GoldProposition, GoldQuestion

# The upstream plain text puts spaces around the links of this article.
VERSION = "LEGIARTI000033238689"


@pytest.mark.corpus
def test_a_whole_chunk_line_with_the_right_amount_is_grounded() -> None:
    version = next(v for v in load_versions(Settings.load().data_dir) if v.version_id == VERSION)
    text = article_text(version.html, version.text)
    start, end = article_lines(version.html, version.text)[0]
    line = text[start:end]
    span_start = text.index("dans le délai de quatre mois")
    span = "dans le délai de quatre mois"
    gold = GoldQuestion(
        question_id="q",
        prompt="?",
        action="answer",
        propositions=(
            GoldProposition(
                on=version.start,
                cid=version.cid,
                version_id=VERSION,
                subject="décision du directeur",
                condition="après délivrance du récépissé",
                value="quatre",
                unit=Unit.MONTH,
                span=span,
                span_start=span_start,
                span_end=span_start + len(span),
            ),
        ),
    )
    claim = Claim(
        on=version.start,
        version_id=VERSION,
        subject="décision du directeur",
        condition="après délivrance du récépissé",
        value="4",
        unit="mois",
        quote=line,
    )
    facts = {
        VERSION: VersionFacts(text=text, periods=(Period(valid_from=version.start, valid_to=None),))
    }

    score = score_question(
        Answer(action="answer", claims=(claim,)),
        gold,
        facts,
        [ClaimJudgement(claim_index=0, condition="consistent", supported=True)],
    )

    assert (score.grounded, score.error) == (True, False)
