# Millésime: French tax answers from the law of the right year

Ask an AI assistant about a tax threshold of three years ago and it may quote today's law: a real
citation with the wrong amount. Millésime finds the version in force on the date, quotes it, and has
a program check the quote and the amount.

<!-- report:headline -->
On 417 questions about past dates, Millésime gives the right amount 96% of the time. The same model searching only today's law gives it 13% of the time, and a wrong amount in 24%.
<!-- /report -->

"Today's law" means the texts of 5 August 2026 throughout. The questions come from articles whose
amount changed, so this is not an everyday error rate.

**[Open the demo](https://shoxtears.github.io/millesime/)** (recorded answers). The example below was
chosen because it shows the problem clearly.

<!-- report:hero -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/hero-dark.png">
  <img alt="Above what other income can a farmer no longer deduct a farm loss? Millésime answers from the law of the day: 350 000 F on 31 December 2000, 101 300 € on 1 January 2009, 125 419 € on 8 August 2024. Ordinary AI search answers 127 677 € each time, which is wrong. Behind them, a timeline of the versions of article 156 of the French tax code since 1990. On 417 questions about amounts that changed, Millésime is right for 96%, the same model on today&#x27;s law for 13%." src="docs/media/hero-light.png">
</picture>
<!-- /report -->

**Who it is for:** a tax adviser or a company checking a past year, who today picks the right
version on Légifrance by hand. Here a model reads the date when simple rules cannot; then a database
query keeps only the law of that date, and a program checks the quote and the amount.

<!-- report:figure-comparison -->
![Asked for an amount on a past date, what did each one show?](reports/figures/comparison.svg)

Share of 417 questions. Exploratory: added after the test set was opened.
<!-- /report -->

![The web page: both answers for one date, another date, and what changed in the article between them](docs/media/demo.gif)

## Results

Every row uses the same model and, where it searches, the same search engine. Only Millésime checks and repairs its answers.

<!-- report:comparison-short -->
|  | Right amount | Wrong amount shown | No answer |
| --- | --- | --- | --- |
| The model without the law | 3.1% (13/417) | 1.9% (8/417) | 95.0% (396/417) |
| Ordinary RAG (today's text) | 12.9% (54/417) | 24.5% (102/417) | 62.6% (261/417) |
| Ordinary RAG, told its text is today's | 7.2% (30/417) | 4.8% (20/417) | 88.0% (367/417) |
| Single search of the law on that date | 94.5% (394/417) | 1.4% (6/417) | 4.1% (17/417) |
| Millésime | 95.9% (400/417) | 0.7% (3/417) | 3.4% (14/417) |

Most of the gain comes from storing and searching the law by date. The agent adds 6 right answers of 417. It costs 1.86 times as much and takes 19 s instead of 8 s (medians).

Exploratory: added after the test set was opened.
<!-- /report -->

<!-- report:errors-short -->
The table compares amounts only. A stricter score, fixed in advance, also checks the version, the quote and the conditions: 394 of 416 cases pass (94.7%). Millésime answered 288 of the 297 cases that have an answer (97.0%), and of 288 answers shown, 9 hold an error (3.1%). The true rate could be up to 5.4%, so the 5% target was not proven.
<!-- /report -->

<!-- report:hard-short -->
On 27 hard questions, too few for a rate, Millésime gets 24 right and shows 2 wrong amounts; ordinary search gets 16 right and shows 1 wrong, as many of these amounts are still in force. A single dated search gets 20 right. The weak spot is rules that keep the old amount for cases begun before a date: 3 of 6 right.
<!-- /report -->

<!-- report:dates-short -->
The date was read correctly in 44 of 50 unseen questions; 3 of the 6 misses were given with confidence. The program faults found there were corrected later, and the corrected reader was not tested on new questions.
<!-- /report -->

## Three choices and the numbers behind them

<!-- report:decisions-short -->
- **Exact search beats an index here.** The usual fast index misses 10% of the best passages once filtered by date (95% at its default setting). Checking every passage costs only 0.03 s more. [Record](docs/adr/0001-exact-vector-search.md).
- **One model causes most of the wait.** Search takes 74% of the agent's time on test, nearly all of it the model that reorders the passages. [Record](docs/adr/0007-how-many-passages-to-rerank.md).
- **The agent stays, for now.** Calling the agent only when a single search fails took a median of 9.0 s per question instead of 19.4 s, with 14 cases with an error against 9 of 416. That difference could be chance (p = 0.27). The trial came after the test set was opened, so the registered result stands. [Record](docs/adr/0008-single-search-first.md).
<!-- /report -->

![Mean seconds per question, by step](reports/figures/steps.svg)

A fine-tuned search model and a safety layer were [measured and dropped](docs/EVALUATION.md#decisions).
Their rules were [committed](docs/PREREGISTRATION.md) before the questions were written, and
[every reading of the test file is logged](docs/EVALUATION.md#how-often-the-closed-sets-were-opened).

## How it works

```mermaid
flowchart LR
    Q["Question"] --> D["Read the date<br/>(rules, then model)"]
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

- **Store and search:** PostgreSQL with word search (BM25) and vectors (pgvector). Its
  [key](docs/adr/0002-temporal-primary-key.md) forbids two versions of an article on one day.
- **Agent:** LangGraph and Claude Haiku, with limits on calls, searches and cost.
- **Check:** [a program, not a model](docs/adr/0003-verifier-without-a-model.md), compares version,
  date, quote and amount with the database.

Around it: a FastAPI server, a Next.js page, and an MCP server that searches, gives one article on a
date, compares two dates, and [checks the claim](docs/EVALUATION.md#checking-the-claim-of-another-assistant)
of another assistant.

<!-- report:claims-short -->
Given ordinary search's answers on test, `check_claim` rejected 96 of 102 wrong amounts. It also rejected 22 of 54 right amounts and could not confirm 1 more: a right amount does not pass when its quote, taken from today's text, is not in the law of that date. It does not know whether the amount answers the question.
<!-- /report -->

<!-- report:injection-short -->
20 made-up law texts with a planted instruction, each given to both systems: of 40 runs, 0 obeyed it and 0 reached the user; the agent refused without need in 3 of 20. Not tested: instructions in the question and attacks that adapt.
<!-- /report -->

## Try it

With Docker, without an API key; the answers are recorded:

```bash
make demo
```

The page is at http://localhost:3100 after a few minutes; `make demo-down` stops it.

To work on the code (Python 3.13, `uv`, Docker):

```bash
make setup data up ingest
make ci
make api    # port 8100, recorded answers
make web    # the page, port 3100, in a second terminal
```

`make mcp` starts the MCP server. Live questions need an Anthropic key, `MILLESIME_API_MODE=live` and
`make index`, which takes hours on a laptop. Each call is checked against a spending limit first.
`make trace` shows [one question step by step](docs/tracing.md); it needs stored replies that are not
in the repository.

## How it was built

I picked the problem, set the spending limit, approved the plan, and asked for a measured number
behind every claim. Coding agents (Claude Code) wrote the code, the benchmark questions and these
texts, and worked out most of the detailed design. Separate agents reviewed the work; their findings
were fixed or recorded as limits. Every result above is generated from recorded runs, and CI fails if
one differs.

## Limits

- No lawyer reviewed the questions or the answers. Models wrote and checked the questions; a program
  computed the right amounts of the main test.
- The check by program does not see meaning: a right quote for the wrong taxpayer passes it, and
  nothing else catches that.
- An editor's note (NOTA) often says from when a version applies. The model does not see it yet; it
  is the next thing to try for rules that keep the old amount for cases begun before a date.
- It answers for the text in force on a day. Amounts indexed every year enter the Code months after
  the finance law, so the amount for the income of a year can stand in a version of the next year.
- The texts end on 2026-08-05, so they lack the move of the VAT rules to another code on 1 January
  2027. They also leave out the tax administration's guidance and court decisions.
- The servers are for local use: they check no identity.

## Read more

[Case study](docs/CASE.md) · [Evaluation report, with intervals and every negative result](docs/EVALUATION.md) ·
[Protocol and deviations](docs/PREREGISTRATION.md) · [Dataset card](docs/dataset-card.md) ·
[Model card](docs/model-card.md) · [Decision records](docs/adr)

Code: [MIT](LICENSE). Law texts: Légifrance through fiscal-fr-bench, see [NOTICE](NOTICE.md).
