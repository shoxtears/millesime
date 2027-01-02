# Millésime: French tax answers from the law of the right year

Ask an AI assistant what a tax threshold was in 2009 and it may quote today's law, with a real
citation and the wrong amount. Millésime finds the version in force on the date, quotes it, and has
a program check the quote and the amount.

<!-- report:headline -->
On 417 questions about past dates, Millésime gives the right amount 96% of the time. The same model searching only today's law gives it 13% of the time, and a wrong amount in 24%.
<!-- /report -->

The questions come from articles whose amount changed, so this is not an everyday error rate.

**[Open the demo](https://shoxtears.github.io/millesime/)**: it replays recorded answers in the
browser. The example in the picture was chosen because it shows the problem clearly.

<!-- report:hero -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/hero-dark.png">
  <img alt="Above what other income can a farmer no longer deduct a farm loss? Millésime answers from the law of the day: 350 000 F on 31 December 2000, 101 300 € on 1 January 2009, 125 419 € on 8 August 2024. Ordinary AI search answers 127 677 € each time, which is wrong. Behind them, a timeline of the versions of article 156 of the French tax code since 1990. On 417 questions about amounts that changed, Millésime is right for 96%, the same model on today&#x27;s law for 13%." src="docs/media/hero-light.png">
</picture>
<!-- /report -->

**Who it is for:** a tax adviser or a company checking a past year. Today they open the article on
Légifrance, pick the version for the date and read it against the question. Two steps are plain code
here, because a model must not guess them: a database query keeps only the law of the date, and a
program checks the quote and the amount.

<!-- report:figure-comparison -->
![Asked for an amount on a past date, what did each one show?](reports/figures/comparison.svg)

Share of 417 questions. Exploratory: added after the test set was opened.
<!-- /report -->

![The web page: both answers for one date, another date, and what changed in the article between them](docs/media/demo.gif)

## Results

Every row uses the same model and, where it searches, the same search engine. The second ordinary
RAG is told on which dates its passages apply. Only Millésime checks and repairs its answers.

<!-- report:comparison-short -->
|  | Right amount | Wrong amount shown | No answer |
| --- | --- | --- | --- |
| The model without the law | 3.1% (13/417) | 1.9% (8/417) | 95.0% (396/417) |
| Ordinary RAG (today's text) | 12.9% (54/417) | 24.5% (102/417) | 62.6% (261/417) |
| Ordinary RAG, told its text is today's | 7.2% (30/417) | 4.8% (20/417) | 88.0% (367/417) |
| Single search of the law on that date | 94.5% (394/417) | 1.4% (6/417) | 4.1% (17/417) |
| Millésime | 95.9% (400/417) | 0.7% (3/417) | 3.4% (14/417) |

On this test most of the gain comes from storing and searching the law by date. The agent adds 6 right answers of 417, at 1.86 times the median cost per case and a median of 27 s against 11 s.

Exploratory: this comparison was added after the test set was opened.
<!-- /report -->

<!-- report:hard-short -->
I then added hard questions, too few for a rate. Of the 27 with an amount to give, Millésime gets 24 right and shows 2 wrong amounts; ordinary search gets 16 right and shows 1 wrong, because many of these amounts are still in force. A single dated search gets 20 right. The weak spot of Millésime is the transitional rule, which keeps the old amount for cases begun before a certain date: 3 of 6 right.
<!-- /report -->

<!-- report:dates-short -->
The date was read correctly in 44 of 50 unseen questions; 3 of the 6 misses were given with confidence.
<!-- /report -->

## Three decisions the numbers made

<!-- report:decisions-short -->
- **Exact vector search, no HNSW index.** With the date filter, HNSW at its default `ef_search` keeps 90% of the exact top 50 with `relaxed_order`, 5% without iterative scan. Exact search costs about 30 ms more. [Record](docs/adr/0001-exact-vector-search.md).
- **Search is 74% of the agent's time on test.** On development questions a median search takes 4.1 s with the reranker, 0.12 s without. There 8 passages rank the right version first as often as 40, but answers were only measured with 40. [Record](docs/adr/0007-how-many-passages-to-rerank.md).
- **The agent stays.** The alternative was a single search first, and the agent only when that fails. On test it had 14 cases with an error against 9, of 416. It gave 403 right amounts against 400 and 4 wrong against 3, at a median of 9.0 s per question against 19.4 s and 0.68 USD in all against 0.95. Of the 3 conditions written beforehand, 1 failed; this test set had already been opened. [Record](docs/adr/0008-single-search-first.md).
<!-- /report -->

![Mean seconds per question, by step](reports/figures/steps.svg)

A fine-tuned search model and a safety layer were also [measured and dropped](docs/EVALUATION.md#decisions).
Their pass marks and the agent's were [committed](docs/PREREGISTRATION.md) before this benchmark's
questions were written. Programs opened
the test file <!-- report:test-readings -->22<!-- /report --> times and the second closed
set <!-- report:masked-readings -->9<!-- /report --> times; [each reading is logged](docs/EVALUATION.md#how-often-the-closed-sets-were-opened).

## How it works

```mermaid
flowchart LR
    Q["Question"] --> D["Read the date"]
    D -->|none given| ASK["Ask for it"]
    D --> S["Search the law<br/>of that date"]
    S --> E{"Enough?"}
    E -->|no, twice at most| S
    E -->|still no| R["Refuse"]
    E -->|yes| A["Answer with quote,<br/>amount, condition"]
    A --> V["Check by program<br/>one repair"]
    V -->|fails| R
    V --> O["Quoted answer"]
```

- **Store and search:** PostgreSQL holds word search (BM25) and vectors (pgvector), and its
  [key](docs/adr/0002-temporal-primary-key.md) forbids two versions of an article on one day. A second
  model reorders what was found.
- **Agent:** LangGraph and Claude Haiku. Calls, searches and cost are bounded, and one question can
  be [traced step by step](docs/tracing.md).
- **Check:** [a program, not a model](docs/adr/0003-verifier-without-a-model.md), compares version,
  date, quote and amount with the database.

Around it: a FastAPI server, a Next.js page, and an MCP server that searches, gives one article on a
date, compares two dates, and [checks a claim](docs/EVALUATION.md#checking-the-claim-of-another-assistant)
that another assistant made.

<!-- report:injection-short -->
Of 40 runs on made-up law texts with a planted instruction, 0 obeyed it and 0 reached the user; the agent refused without need in 3 of 20. Not tested: instructions in the user's question, attacks that adapt to the system, languages other than French and English.
<!-- /report -->

## Try it

With Docker, without an API key; the answers are recorded:

```bash
make demo
```

The first start takes a few minutes. The page is at http://localhost:3100; `make demo-down` stops it.

To work on the code (Python 3.13, `uv`, Docker):

```bash
make setup data up ingest
make ci
make api    # port 8100, recorded answers
make web    # the page, port 3100, in a second terminal
```

`make mcp` starts the MCP server. Live questions need an Anthropic key, `MILLESIME_API_MODE=live` and
`make index`, which takes hours on a laptop. Each call is checked against a spending limit first.

## How it was built

I set the goal, chose the stack, set the spending limit, approved the plan, and asked for a measured
number behind every claim. Coding agents (Claude Code) wrote the code, the benchmark questions and
these texts, and worked out most of the detailed design. Separate agents reviewed the work; their
findings were fixed or recorded as limits. Every result above is generated from recorded runs, and CI
fails if one differs.

## Limits

- No lawyer reviewed the questions or the answers. Models wrote and checked the questions; a program
  computed the right amounts of the main test.
- The check by program does not see meaning: a right quote for the wrong taxpayer passes it, and
  nothing else catches that.
- The texts end on 2026-08-05 and leave out the tax administration's guidance and court decisions.
- The servers are for local use: they check no identity.

## Read more

[Case study](docs/CASE.md) · [Evaluation report, with intervals and every negative result](docs/EVALUATION.md) ·
[Protocol and deviations](docs/PREREGISTRATION.md) · [Dataset card](docs/dataset-card.md) ·
[Model card](docs/model-card.md) · [Decision records](docs/adr)

Code: [MIT](LICENSE). Law texts: Légifrance through fiscal-fr-bench, see [NOTICE](NOTICE.md).
