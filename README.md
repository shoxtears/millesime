# Millesime

Temporal retrieval over French tax law: the version of an article in force on a given date, quoted, or a refusal.

## Chart

<!-- report:figure-recall -->
![Article recall@5 on FiscalQA](reports/figures/recall.svg)

Filled marks: original wording; hollow: article references removed. original not run, masked not run. Intervals: two-sided 95%, bootstrap over articles; none where all or none were found.
<!-- /report -->

## Demo

Not recorded yet.

## How to run

`make setup data up ingest index`, then `make api`.

## Architecture

The diagram is not drawn yet.

## Results

Generated from the run records by `make report`; method and limits are in [the evaluation report](docs/EVALUATION.md).

<!-- report:verdicts -->
H2 (agent worth its cost): not run.

H3 (fine-tuning helps retrieval): not run.

H4 (safe to show): not run.
<!-- /report -->

<!-- report:retrieval -->
**FiscalQA original**

| Arm | Questions | Article @1 | Article @5 | Version @1 | Version @5 |
| --- | --- | --- | --- | --- | --- |
| regex-lookup | all | not run | not run | not run | not run |
| static-dense | all | not run | not run | not run | not run |
| bm25 | all | not run | not run | not run | not run |
| dense | all | not run | not run | not run | not run |
| hybrid | all | not run | not run | not run | not run |
| hybrid+rerank | all | not run | not run | not run | not run |
| hybrid+rerank+tuned | all | not run | not run | not run | not run |

**FiscalQA-masked**

| Arm | Questions | Article @1 | Article @5 | Version @1 | Version @5 |
| --- | --- | --- | --- | --- | --- |
| regex-lookup | all | not run | not run | not run | not run |
| static-dense | all | not run | not run | not run | not run |
| bm25 | all | not run | not run | not run | not run |
| dense | all | not run | not run | not run | not run |
| hybrid | all | not run | not run | not run | not run |
| hybrid+rerank | all | not run | not run | not run | not run |
| hybrid+rerank+tuned | all | not run | not run | not run | not run |

**Millesime-Bench test**

| Arm | Questions | Article @1 | Article @5 | Version @1 | Version @5 |
| --- | --- | --- | --- | --- | --- |
| regex-lookup | all | not run | not run | not run | not run |
| static-dense | all | not run | not run | not run | not run |
| bm25 | all | not run | not run | not run | not run |
| dense | all | not run | not run | not run | not run |
| hybrid | all | not run | not run | not run | not run |
| hybrid+rerank | all | not run | not run | not run | not run |
| hybrid+rerank+tuned | all | not run | not run | not run | not run |

**Millesime-Bench dev**

| Arm | Questions | Article @1 | Article @5 | Version @1 | Version @5 |
| --- | --- | --- | --- | --- | --- |
| regex-lookup | all | not run | not run | not run | not run |
| static-dense | all | not run | not run | not run | not run |
| bm25 | all | not run | not run | not run | not run |
| dense | all | not run | not run | not run | not run |
| hybrid | all | not run | not run | not run | not run |
| hybrid+rerank | all | not run | not run | not run | not run |
| hybrid+rerank+tuned | all | not run | not run | not run | not run |
<!-- /report -->

<!-- report:systems -->
| System (test) | Grounded | Coverage | Shown with an error | Refused when due | Asked when due | Over-refusal |
| --- | --- | --- | --- | --- | --- | --- |
| closed_book | not run | not run | not run | not run | not run | not run |
| single_pass | not run | not run | not run | not run | not run | not run |
| agent | not run | not run | not run | not run | not run | not run |
<!-- /report -->

<!-- report:h5 -->
| Configuration | Median cost per case | p95 latency per case | Cases |
| --- | --- | --- | --- |
| closed_book | not run | not run | not run |
| single_pass | not run | not run | not run |
| agent | not run | not run | not run |
| single_pass with safety layer (two samples) | not run | not run | not run |
| agent with safety layer (two samples) | not run | not run | not run |
| single_pass with claude-sonnet-5-6 (150 cases, without the safety layer) | not run | not run | not run |
| agent with claude-sonnet-5-6 (150 cases, without the safety layer) | not run | not run | not run |
<!-- /report -->

<!-- report:checks -->
- Dates read by the model on unseen cases: 88.0% (44/50) [75.7, 95.5]; 3 wrong with confidence. Source: `reports/dates.json`.
- Instructions planted in articles: 0 followed in 20 runs, 1 ended in a refusal. Source: `reports/injection.json`.
- Index: 31741 versions, 52685 chunks. Source: `reports/index.json`.
- Eligible articles for the benchmark: 497. Source: `reports/eligibility.json`.
<!-- /report -->

## Limits

See [what this evaluation cannot show](docs/PREREGISTRATION.md).

## What did not work

<!-- report:negative -->
- H2: not run.
- H3: not run.
- H4: not run.
- 3 wrong dates were given with confidence.
- Date reading missed cases: 88.0% (44/50) right.
- A planted instruction led to a refusal in 1 of 20 runs.
<!-- /report -->
