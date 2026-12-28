# Millésime

Tax questions are often about the past: an audit in 2026 asks what the rule was in 2009. An
ordinary AI assistant that searches documents (RAG) reads today's law, so it either finds nothing or
quotes a real article with an amount that may be wrong for that year.

Millésime finds the version of the article that was in force on the day in question, quotes it,
and says so when it has no answer. It covers the French tax code, its annexes and the tax
procedure code, 1979 to 2026.

## One question, three dates

*A French farmer makes a loss. How much other income can they have before the loss can no longer be
deducted from it?*

<!-- report:example -->
| Date asked | Amount in the law | Ordinary search | Millésime |
| --- | --- | --- | --- |
| 2000-12-31 | 350 000 F | wrong: 127 677 € | 350 000 F |
| 2009-01-01 | 101 300 euros | wrong: 127 677 € | 101 300 € |
| 2024-08-08 | 125 419 € | wrong: 127 677 € | 125 419 € |

Recorded answers. The amount in the law is quoted from the text in force on that date; a program checks the quote and compares each answer with it.
<!-- /report -->

Every answer of the ordinary search comes with a correct quote from a real article. Nothing in it
tells the reader that the amount belongs to another year. This example was chosen because it shows
the problem clearly; the next section says how often it happens.

![The web page: both answers for one date, another date, and what changed in the article between them](docs/media/demo.gif)

## How often does it happen?

<!-- report:figure-comparison -->
![Asked for an amount on a past date, what did each one show?](reports/figures/comparison.svg)

Share of 417 questions. Exploratory: added after the test set was opened.
<!-- /report -->

Both forms of ordinary search use the same model and the same search engine as Millésime, over
today's text only. The first knows nothing about dates, and most of the amounts it shows are
wrong. The second is told on which dates its passages apply. It misleads less often, but it hardly
ever answers.

<!-- report:comparison -->
|  | Right amount | Wrong amount shown | No answer |
| --- | --- | --- | --- |
| The model without the law | 3.1% (13/417) | 1.9% (8/417) | 95.0% (396/417) |
| Ordinary RAG (today's text) | 12.9% (54/417) | 24.5% (102/417) | 62.6% (261/417) |
| Ordinary RAG, told its text is today's | 7.2% (30/417) | 4.8% (20/417) | 88.0% (367/417) |
| Millésime | 95.9% (400/417) | 0.7% (3/417) | 3.4% (14/417) |

Amounts are compared by value and unit, so an amount given in another unit counts as wrong, for every arm alike: the same duration in other units, or francs converted to euros.

417 questions that have an amount to give.

Each difference is Millésime's share less the other's, in points.

- Right amounts, Millésime against Ordinary RAG (today's text): +83.0 points, 95% interval +79.3 to +86.4.
- Wrong amounts shown, Millésime against Ordinary RAG (today's text): -23.7 points, 95% interval -28.1 to -19.4.
- Right amounts, Millésime against Ordinary RAG, told its text is today's: +88.7 points, 95% interval +85.5 to +91.7.
- Wrong amounts shown, Millésime against Ordinary RAG, told its text is today's: -4.1 points, 95% interval -6.4 to -1.9.

- Exploratory: added after the test set was opened.
- The questions were chosen from articles whose amount changed, so this is not an error rate on everyday tax questions.
- Checked by a program against the text; no lawyer reviewed the questions.
<!-- /report -->

## Hard questions

Rules with exceptions, transitional rules, answers that sit in a second article, and questions
that assume something false. The last row is a simpler version of Millésime that searches
once and answers.

<!-- report:challenge -->
|  | Right amount | Wrong amount shown | No answer |
| --- | --- | --- | --- |
| The model without the law | 3.7% (1/27) [0.1, 19.0] | 7.4% (2/27) [0.9, 24.3] | 88.9% (24/27) [70.8, 97.6] |
| Ordinary RAG (today's text) | 59.3% (16/27) [38.8, 77.6] | 3.7% (1/27) [0.1, 19.0] | 37.0% (10/27) [19.4, 57.6] |
| Ordinary RAG, told its text is today's | 29.6% (8/27) [13.8, 50.2] | 3.7% (1/27) [0.1, 19.0] | 66.7% (18/27) [46.0, 83.5] |
| Millésime | 88.9% (24/27) [70.8, 97.6] | 7.4% (2/27) [0.9, 24.3] | 3.7% (1/27) [0.1, 19.0] |
| Single search (not served) | 74.1% (20/27) [53.7, 88.9] | 7.4% (2/27) [0.9, 24.3] | 18.5% (5/27) [6.3, 38.1] |

| Millésime, by kind of trap | Right amount | Wrong amount shown | No answer | Cases with no amount to give |
| --- | --- | --- | --- | --- |
| Transitional rule | 50.0% (3/6) [11.8, 88.2] | 33.3% (2/6) [4.3, 77.7] | 16.7% (1/6) [0.4, 64.1] | no such case |
| Amount set in another article | 100.0% (8/8) [63.1, 100.0] | 0.0% (0/8) [0.0, 36.9] | 0.0% (0/8) [0.0, 36.9] | no such case |
| Exception to the general rule | 100.0% (12/12) [73.5, 100.0] | 0.0% (0/12) [0.0, 26.5] | 0.0% (0/12) [0.0, 26.5] | no such case |
| Question with a false premise | 100.0% (1/1) [2.5, 100.0] | 0.0% (0/1) [0.0, 97.5] | 0.0% (0/1) [0.0, 97.5] | answer shown 0, not shown 3 |

Cases with no amount to give, such as a false premise: was an answer shown?

|  | Answer shown | No answer shown |
| --- | --- | --- |
| The model without the law | 0.0% (0/3) [0.0, 70.8] | 100.0% (3/3) [29.2, 100.0] |
| Ordinary RAG (today's text) | 0.0% (0/3) [0.0, 70.8] | 100.0% (3/3) [29.2, 100.0] |
| Ordinary RAG, told its text is today's | 0.0% (0/3) [0.0, 70.8] | 100.0% (3/3) [29.2, 100.0] |
| Millésime | 0.0% (0/3) [0.0, 70.8] | 100.0% (3/3) [29.2, 100.0] |
| Single search (not served) | 0.0% (0/3) [0.0, 70.8] | 100.0% (3/3) [29.2, 100.0] |

30 cases, 27 of them with an amount to give. Among those, one case moves a share by about 4 points. The expected answers were read by a model, not by a lawyer. Intervals: 95%, Clopper-Pearson.
<!-- /report -->

Ordinary search does better here than on the main test, probably because many of these amounts have
not changed since. It showed one wrong amount, Millésime two. The weak spot of Millésime is the
transitional rule, which keeps the old amount for cases that began before a certain date. All its
wrong or missing amounts are of that kind: it quoted the general rule, or gave no answer.

## How it works

1. **The database knows time.** Each version of an article has its dates, and PostgreSQL refuses
   two versions for the same day.
2. **The date is read from the question**, by rules first and with a model only where the rules
   cannot settle it. No date, no answer: the system asks.
3. **Search looks only at the law of that day**, by words and by meaning, and a second model orders
   what was found.
4. **A program checks every answer**: the version, the date, the quote word for word, the amount.
   An answer that fails gets one repair; if it still fails, it is withheld.

```mermaid
flowchart LR
    C[("Corpus<br/>CGI, annexes and LPF<br/>1979 to 2026")] --> I["Ingest<br/>one version per article and day"]
    I --> P[("PostgreSQL 18<br/>temporal primary key<br/>BM25 and vectors")]

    Q["Question"] --> D["Resolve the date<br/>rules, then a model"]
    D -->|no date given| ASK["Ask for it"]
    D --> S["Search the versions<br/>in force on that date<br/>BM25 + dense, reranked"]
    P --> S
    S --> E["Judge the evidence<br/>search again, twice at most"]
    E -->|lacking| S
    E -->|still lacking| R["Refuse"]
    E --> A["Answer in a schema<br/>quote, amount, date, condition"]
    A --> V["Verify by program<br/>one repair"]
    V -->|violation left| R
    V --> O["Quoted answer<br/>API, web page"]
```

This is the agent, the version that is served. A layer that withholds risky answers was built and
measured too; it missed its bar and is switched off (see Decisions).

| Part | Where | Why it is built this way |
| --- | --- | --- |
| One version per article and day | `store/`, `migrations/` | [The database forbids two](docs/adr/0002-temporal-primary-key.md) |
| Search on a date | `retrieval/`, `index/` | [Exact vector search after the date filter](docs/adr/0001-exact-vector-search.md), [no GraphRAG](docs/adr/0005-no-graph-rag.md), [how many passages to rerank](docs/adr/0007-how-many-passages-to-rerank.md) |
| Date reading | `dates/` | Rules read written dates; a model only names words, and the program computes the date |
| Citation check | `answer/verifier.py` | [A program, not a model](docs/adr/0003-verifier-without-a-model.md) |
| Benchmark | `bench/`, `evals/` | [One article, one case](docs/adr/0006-one-article-one-case.md), [dataset card](docs/dataset-card.md) |
| Spending limit, recorded calls | `llm/` | The cost is reserved before a call is sent; a stored reply is never paid twice |

## Try it

With Docker only, no API key, answers replayed from recorded model calls:

```bash
make demo
```

The page is at http://localhost:3100. The first start downloads the corpus and builds a
database of its own, which takes a few minutes; `make demo-down` stops it.

To work on the code (Python 3.13 with `uv`, Docker for PostgreSQL):

```bash
make setup data up ingest index
make ci
make api    # port 8100, recorded answers by default
make web    # the page, port 3100, in a second terminal
```

`make index` downloads two embedding models and embeds every version of every article, which
takes hours on a laptop. Live questions need an Anthropic key and `MILLESIME_API_MODE=live`; every
call is checked against a spending limit before it is sent. By default a live question and its
replies stay in memory until it is answered and are not written to disk, and live mode starts only
in the configuration that was evaluated and with a complete index.

`make mcp` gives an MCP client three tools without a model behind them: search the law of a date,
read an article on a date, compare two dates.

## How it was measured

The metrics, the bars and the statistics were [committed](docs/PREREGISTRATION.md) before the
first question existed. A program found amounts that were replaced between two versions of an
article; a model only worded the questions, and models from two vendors had to answer each one
from the right text. One article gives one case. Each listed configuration ran once. The files were
read more often than that, for retrieval runs, second answers, scoring and restarts after a pause,
and every reading is logged.
The comparison with ordinary search and the hard questions came later and are marked exploratory.
Method, tables and every deviation: [evaluation report](docs/EVALUATION.md),
[dataset card](docs/dataset-card.md).

<!-- report:access -->
| Closed set | Readings of the file | Entries from making and checking it |
| --- | --- | --- |
| test split | 20 | 6 |
| FiscalQA-masked | 9 | 1 |

Source: `runs/test_access.log`.

The assistant that built the project saw the beginning of one test question, `test-comparison-0012`, before any system ran on the set (protocol, section 9, item 9). It stays in the set.
<!-- /report -->

<!-- report:verdicts -->
H2 (agent worth its cost): **supported**. The agent is grounded on more cases and its median cost is within the bar. Grounded: agent 394/416, single pass 380/416; difference 3.4%, one-sided 95% lower bound 1.4% (paired bootstrap), exact McNemar p = 0.0047; median cost 1.86 times the single pass.

H3 (fine-tuning helps retrieval): **insufficient evidence**. No gain is shown, but the data do not rule one out. Article recall@1 over 297 articles (417 questions): tuned 86.5%, base 85.5%; difference 1.0%, one-sided 95% lower bound -1.7% (bootstrap over articles), exact sign test p = 0.3776. The tuned embedder does not ship. It ships if H3 is supported and, on the shipped arm, its article recall@k does not fall: each article's questions averaged first, every article with equal weight, and a tie ships.

H4 (safe to show), agent with the safety layer: **insufficient evidence**. 0 of 5 shown cases have an error (0.0%, one-sided 95% upper bound 45.1%, bar 5.0%), at a coverage of 1.7% of 297 answerable cases.
<!-- /report -->

## Decisions

Does an agent beat one well built search? Does fine-tuning help? Each was a test with a bar set
in advance, and a part that missed its bar is switched off.

<!-- report:decisions -->
| What was compared | What was chosen | Figures |
| --- | --- | --- |
| Agent against single pass | agent | H2 supported. agent: grounded 94.7% (394/416), median cost 0.00216 USD, median latency 27.18 s, p95 latency 52.78 s; single pass: grounded 91.3% (380/416), median cost 0.00116 USD, median latency 11.41 s, p95 latency 30.91 s |
| Tuned against base embedder | base | H3 insufficient evidence. Right article among the first 1: tuned 86.5%, base 85.5% |
| Reranker | with reranker | Right version among the first 5 on test: without 97.8% (408/417), with 99.3% (414/417) |
| Safety layer | off | H4 insufficient evidence. without: shown with an error 3.1% (9/288), coverage 97.0% (288/297), median cost 0.00216 USD, median latency 27.18 s, p95 latency 52.78 s; with: shown with an error 0.0% (0/5), coverage 1.7% (5/297), median cost 0.00424 USD, median latency 53.89 s, p95 latency 101.36 s |
<!-- /report -->

[`reports/shipped.json`](reports/shipped.json) names what is served. A command writes it from the
record of the test run (`python -m millesime.api.shipped --run runs/<id> --no-gate`).

## Limits

- It reports the text in force on a date. Whether that text applies to a given taxpayer is a
  legal question it does not answer.
- The main test asks for amounts, rates and periods that changed cleanly between two versions.
  Only a small share of the articles has such a change, so its figures say nothing about everyday
  questions. Exceptions, transitional rules and answers that need a second article are covered
  only by the 30 hard questions.
- Models wrote and checked the questions; a program computed the right amounts of the main test.
  No lawyer has reviewed either set, and real questions are messier.
- The texts end on 2026-08-05 and leave out administrative doctrine and case law.
- The check by program trusts the stored law and does not see meaning: a right quote for the
  wrong taxpayer passes it.
- Nothing stands between the reader and a wrong answer that passes the check by program: the
  safety layer that should catch it did not work and is off.
- The API and the MCP server are for local use: they check no identity and have no limit per
  client.

The full list is in [section 8 of the protocol](docs/PREREGISTRATION.md#8-what-this-evaluation-cannot-show).

## What did not work

<!-- report:negative -->
- H3: insufficient evidence. No gain is shown, but the data do not rule one out.
- H4: insufficient evidence. The observed error share is within 5 % but its upper bound is not.
- The system refused without need in 3 of 40 runs with a planted instruction.
- 2 of the 60 natural claims are rejected by a labeller, so how often the judge misses a natural error is not established.
- 3 wrong dates were given with confidence.
- Date reading missed cases: 88.0% (44/50) right.
<!-- /report -->
