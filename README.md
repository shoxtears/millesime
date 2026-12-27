# Millesime

Temporal retrieval over French tax law: the version of an article in force on a given date, quoted, or a refusal.

## Chart

<!-- report:figure-recall -->
![Article recall@5 on FiscalQA](reports/figures/recall.svg)

Filled marks: original wording; hollow: article references removed. original n = 209 questions, masked not run. Intervals: two-sided 95%, bootstrap over articles; none where all or none were found.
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
| regex-lookup | all | 73.2% (153/209) | 73.2% (153/209) [49.2, 91.3] | 73.2% (153/209) | 73.2% (153/209) [49.4, 91.4] |
| regex-lookup | named | 87.4% (153/175) | 87.4% (153/175) [65.2, 100.0] | 87.4% (153/175) | 87.4% (153/175) [65.6, 100.0] |
| regex-lookup | never named | 0.0% (0/34) | 0.0% (0/34) | 0.0% (0/34) | 0.0% (0/34) |
| static-dense | all | 77.5% (162/209) | 92.3% (193/209) [83.3, 97.3] | 0.0% (0/209) | 0.0% (0/209) |
| static-dense | named | 80.0% (140/175) | 91.4% (160/175) [79.8, 97.1] | 0.0% (0/175) | 0.0% (0/175) |
| static-dense | never named | 64.7% (22/34) | 97.1% (33/34) [85.7, 100.0] | 0.0% (0/34) | 0.0% (0/34) |
| bm25 | all | 84.7% (177/209) | 100.0% (209/209) | 84.7% (177/209) | 100.0% (209/209) |
| bm25 | named | 82.9% (145/175) | 100.0% (175/175) | 82.9% (145/175) | 100.0% (175/175) |
| bm25 | never named | 94.1% (32/34) | 100.0% (34/34) | 94.1% (32/34) | 100.0% (34/34) |
| dense | all | 87.1% (182/209) | 100.0% (209/209) | 87.1% (182/209) | 100.0% (209/209) |
| dense | named | 87.4% (153/175) | 100.0% (175/175) | 87.4% (153/175) | 100.0% (175/175) |
| dense | never named | 85.3% (29/34) | 100.0% (34/34) | 85.3% (29/34) | 100.0% (34/34) |
| hybrid | all | 89.5% (187/209) | 100.0% (209/209) | 89.5% (187/209) | 100.0% (209/209) |
| hybrid | named | 87.4% (153/175) | 100.0% (175/175) | 87.4% (153/175) | 100.0% (175/175) |
| hybrid | never named | 100.0% (34/34) | 100.0% (34/34) | 100.0% (34/34) | 100.0% (34/34) |
| hybrid+rerank | all | 92.3% (193/209) | 100.0% (209/209) | 92.3% (193/209) | 100.0% (209/209) |
| hybrid+rerank | named | 90.9% (159/175) | 100.0% (175/175) | 90.9% (159/175) | 100.0% (175/175) |
| hybrid+rerank | never named | 100.0% (34/34) | 100.0% (34/34) | 100.0% (34/34) | 100.0% (34/34) |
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
| regex-lookup | all | 0.0% (0/84) | 0.0% (0/84) | 0.0% (0/84) | 0.0% (0/84) |
| regex-lookup | comparison | 0.0% (0/14) | 0.0% (0/14) | 0.0% (0/14) | 0.0% (0/14) |
| regex-lookup | explicit twin | 0.0% (0/48) | 0.0% (0/48) | 0.0% (0/48) | 0.0% (0/48) |
| regex-lookup | implicit date | 0.0% (0/22) | 0.0% (0/22) | 0.0% (0/22) | 0.0% (0/22) |
| static-dense | all | 41.7% (35/84) | 52.4% (44/84) [38.7, 65.6] | 6.0% (5/84) | 6.0% (5/84) [1.2, 11.1] |
| static-dense | comparison | 28.6% (4/14) | 35.7% (5/14) [14.3, 64.3] | 0.0% (0/14) | 0.0% (0/14) |
| static-dense | explicit twin | 50.0% (24/48) | 58.3% (28/48) [37.5, 79.2] | 10.4% (5/48) | 10.4% (5/48) [2.1, 18.8] |
| static-dense | implicit date | 31.8% (7/22) | 50.0% (11/22) [27.3, 72.7] | 0.0% (0/22) | 0.0% (0/22) |
| bm25 | all | 94.0% (79/84) | 100.0% (84/84) | 94.0% (79/84) | 100.0% (84/84) |
| bm25 | comparison | 78.6% (11/14) | 100.0% (14/14) | 78.6% (11/14) | 100.0% (14/14) |
| bm25 | explicit twin | 95.8% (46/48) | 100.0% (48/48) | 95.8% (46/48) | 100.0% (48/48) |
| bm25 | implicit date | 100.0% (22/22) | 100.0% (22/22) | 100.0% (22/22) | 100.0% (22/22) |
| dense | all | 82.1% (69/84) | 97.6% (82/84) [93.8, 100.0] | 82.1% (69/84) | 97.6% (82/84) [93.8, 100.0] |
| dense | comparison | 85.7% (12/14) | 92.9% (13/14) [78.6, 100.0] | 85.7% (12/14) | 92.9% (13/14) [78.6, 100.0] |
| dense | explicit twin | 87.5% (42/48) | 100.0% (48/48) | 87.5% (42/48) | 100.0% (48/48) |
| dense | implicit date | 68.2% (15/22) | 95.5% (21/22) [86.4, 100.0] | 68.2% (15/22) | 95.5% (21/22) [86.4, 100.0] |
| hybrid | all | 91.7% (77/84) | 100.0% (84/84) | 91.7% (77/84) | 100.0% (84/84) |
| hybrid | comparison | 92.9% (13/14) | 100.0% (14/14) | 92.9% (13/14) | 100.0% (14/14) |
| hybrid | explicit twin | 95.8% (46/48) | 100.0% (48/48) | 95.8% (46/48) | 100.0% (48/48) |
| hybrid | implicit date | 81.8% (18/22) | 100.0% (22/22) | 81.8% (18/22) | 100.0% (22/22) |
| hybrid+rerank | all | 100.0% (84/84) | 100.0% (84/84) | 100.0% (84/84) | 100.0% (84/84) |
| hybrid+rerank | comparison | 100.0% (14/14) | 100.0% (14/14) | 100.0% (14/14) | 100.0% (14/14) |
| hybrid+rerank | explicit twin | 100.0% (48/48) | 100.0% (48/48) | 100.0% (48/48) | 100.0% (48/48) |
| hybrid+rerank | implicit date | 100.0% (22/22) | 100.0% (22/22) | 100.0% (22/22) | 100.0% (22/22) |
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
