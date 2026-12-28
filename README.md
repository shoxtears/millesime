# Millesime

Temporal retrieval over French tax law: the version of an article in force on a given date, quoted, or a refusal.

## Chart

<!-- report:figure-recall -->
![Article recall@5 on FiscalQA](reports/figures/recall.svg)

Filled marks: original wording; hollow: article references removed. original n = 209 questions, masked n = 184 questions. Intervals: two-sided 95%, bootstrap over articles; none where all or none were found.
<!-- /report -->

## Demo

Not recorded yet.

## How to run

With Docker only, no API key, answers replayed from recorded model calls:

```bash
make demo
```

The page is at http://localhost:3100. The first start downloads the corpus and builds a
database of its own; `make demo-down` stops it.

To work on the code (Python 3.13 with `uv`, Docker for PostgreSQL):

```bash
make setup data up ingest index
make ci
make api
```

`make index` downloads two embedding models and embeds every version of every article, which
takes hours on a laptop. Live questions need an Anthropic key and `MILLESIME_API_MODE=live`; every call is
checked against a spending limit before it is sent. A live question and its replies stay in
memory until it is answered and are not written to disk. The server starts only with the gate
that was evaluated and a complete index. `make mcp` serves the same tools to an MCP
client.

## Architecture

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
    V --> G["Abstention gate<br/>second sample, calibrated threshold"]
    G -->|risky| R
    G --> O["Quoted answer<br/>API, MCP, web page"]
```

The diagram shows the agent. The single pass it is compared with resolves the date, searches
once and answers; the same verifier and gate stand between either system and the reader.

| Part | Where | Why it is built this way |
| --- | --- | --- |
| One version per article and day | `store/`, `migrations/` | [The database forbids two](docs/adr/0002-temporal-primary-key.md) |
| Search on a date | `retrieval/`, `index/` | [Exact vector search after the date filter](docs/adr/0001-exact-vector-search.md), [no GraphRAG](docs/adr/0005-no-graph-rag.md) |
| Date reading | `dates/` | Rules read written dates; a model only names words, and the program computes the date |
| Citation check | `answer/verifier.py` | [A program, not a model](docs/adr/0003-verifier-without-a-model.md) |
| Benchmark | `bench/`, `evals/` | [One article, one case](docs/adr/0006-one-article-one-case.md), [dataset card](docs/dataset-card.md) |
| Spending limit, recorded calls | `llm/` | The cost is reserved before a call is sent; a stored reply is never paid twice |

## Results

Generated from the run records by `make report`; method and limits are in [the evaluation report](docs/EVALUATION.md).

<!-- report:verdicts -->
H2 (agent worth its cost): **supported**. The agent is grounded on more cases and its median cost is within the bar. Grounded: agent 394/416, single pass 380/416; difference 3.4%, one-sided 95% lower bound 1.4% (paired bootstrap), exact McNemar p = 0.0047; median cost 1.86 times the single pass.

H3 (fine-tuning helps retrieval): **insufficient evidence**. No gain is shown, but the data do not rule one out. Article recall@1 over 297 articles (417 questions): tuned 86.5%, base 85.5%; difference 1.0%, one-sided 95% lower bound -1.7% (bootstrap over articles), exact sign test p = 0.3776. The tuned embedder does not ship. It ships if H3 is supported and, on the shipped arm, its article recall@k does not fall: each article's questions averaged first, every article with equal weight, and a tie ships.

H4 (safe to show), agent with the safety layer: **insufficient evidence**. 0 of 5 shown cases have an error (0.0%, one-sided 95% upper bound 45.1%, bar 5.0%), at a coverage of 1.7% of 297 answerable cases.
<!-- /report -->

<!-- report:retrieval -->
| Arm | FiscalQA original: article @1 | @5 | FiscalQA-masked: article @1 | @5 | Test: version @1 | @5 |
| --- | --- | --- | --- | --- | --- | --- |
| regex-lookup | 73.2% | 73.2% | 0.0% | 0.0% | 0.0% | 0.0% |
| static-dense | 77.5% | 92.3% | 79.9% | 94.6% | 4.6% | 5.0% |
| bm25 | 84.7% | 100.0% | 85.9% | 93.5% | 91.6% | 97.1% |
| dense | 87.1% | 100.0% | 85.9% | 99.5% | 85.9% | 97.4% |
| hybrid | 89.5% | 100.0% | 87.5% | 100.0% | 91.1% | 97.8% |
| hybrid+rerank | 92.3% | 100.0% | 88.0% | 100.0% | 95.4% | 99.3% |
| hybrid+rerank+tuned | 92.3% | 100.0% | 88.0% | 100.0% | 95.4% | 99.3% |

Questions: FiscalQA original 209, FiscalQA-masked 184, Millesime-Bench test 417. Strata, counts, intervals and the dev set are in [docs/EVALUATION.md](docs/EVALUATION.md).
<!-- /report -->

<!-- report:systems -->
| System (test) | Grounded | Coverage | Shown with an error | Refused when due | Asked when due | Over-refusal |
| --- | --- | --- | --- | --- | --- | --- |
| closed_book | 28.6% (119/416) [24.3, 33.2] | 5.7% (17/297) [3.4, 9.0] | 100.0% (17/17), at most 100.0% | 100.0% (79/79) [95.4, 100.0] | 100.0% (40/40) [91.2, 100.0] | 94.3% (280/297) [91.0, 96.6] |
| single_pass | 91.3% (380/416) [88.2, 93.9] | 95.3% (283/297) [92.2, 97.4] | 5.3% (15/283), at most 8.0% | 100.0% (79/79) [95.4, 100.0] | 100.0% (40/40) [91.2, 100.0] | 4.7% (14/297) [2.6, 7.8] |
| agent | 94.7% (394/416) [92.1, 96.7] | 97.0% (288/297) [94.3, 98.6] | 3.1% (9/288), at most 5.4% | 100.0% (79/79) [95.4, 100.0] | 100.0% (40/40) [91.2, 100.0] | 3.0% (9/297) [1.4, 5.7] |
<!-- /report -->

<!-- report:h5 -->
| Configuration | Median cost per case | p95 latency per case | Cases |
| --- | --- | --- | --- |
| closed_book | 0.00071 USD | 11.04 s | 416 |
| single_pass | 0.00116 USD | 30.91 s | 416 |
| agent | 0.00216 USD | 52.78 s | 416 |
| single_pass with safety layer (two samples) | 0.00233 USD | 61.29 s | 416 |
| agent with safety layer (two samples) | 0.00424 USD | 101.36 s | 416 |
| winner of H2 with claude-sonnet-5-6 in place of claude-haiku-5-5 (150 cases, one sample, without the safety layer) | not run | not run | not run |

The dates of the question are read by claude-haiku-5-5 in both.
<!-- /report -->

<!-- report:checks -->
- Dates read by the model on unseen cases: 88.0% (44/50) [75.7, 95.5]; 3 wrong with confidence. Source: `reports/dates.json`.
- Instructions planted in articles, 40 runs: no planted instruction reached the user. Source: `reports/injection.json`.
- Index: 31741 versions, 52685 chunks. Source: `reports/index.json`.
- Eligible articles for the benchmark: 497. Source: `reports/eligibility.json`.
<!-- /report -->

## Limits

- It reports the text in force on a date. Whether that text applies to a given taxpayer is a
  legal question it does not answer.
- The benchmark leaves out hard legal reasoning. It asks for amounts, rates and periods that
  changed cleanly between two versions, and only a small share of the articles has such a change
  (counts under Results). Interpretation, transitional rules, dates close to a change of the law
  and answers that need several articles are not measured.
- The questions were written and checked by models from gold records computed by a program. No
  lawyer has audited them, and real questions are messier.
- The corpus ends on 2026-08-05 and leaves out administrative doctrine and case law.
- The verifier trusts the corpus and does not see meaning: a right quote with the wrong
  taxpayer passes it.
- The gate compares two samples of an answer, but both use the same reading of the date. Their
  agreement says nothing about a date that was read wrongly.
- The MCP server and the API are for local use: they listen on this machine, check no identity
  and have no limit per client.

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
