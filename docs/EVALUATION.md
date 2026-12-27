# Evaluation

Every number below is written by `make report` from the runs named in `reports/confirmatory.json`; `make check-report` fails when one differs. A role without a run reads "not run".

## Protocol

<!-- report:protocol -->
[Evaluation protocol](PREREGISTRATION.md), committed as `0a6a91d`.
<!-- /report -->

## How often the closed sets were opened

<!-- report:access -->
| Closed set | Readings of the file | Entries from making and checking it |
| --- | --- | --- |
| test split | 0 | 0 |
| FiscalQA-masked | 0 | 0 |

Source: `runs/test_access.log`.
<!-- /report -->

## H1. Naming the article makes the public benchmark easy

Bar: none, descriptive.

<!-- report:h1 -->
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

Intervals at 5 are two-sided 95%, from a bootstrap that resamples articles. H1 is descriptive and has no bar. A share of all or of none has no interval, because a bootstrap cannot give one.

| Neighbouring arms (test) | Change | Test | Articles |
| --- | --- | --- | --- |
| regex-lookup to static-dense | not run | not run | not run |
| static-dense to bm25 | not run | not run | not run |
| bm25 to dense | not run | not run | not run |
| dense to hybrid | not run | not run | not run |
| hybrid to hybrid+rerank | not run | not run | not run |
| hybrid+rerank to hybrid+rerank+tuned | not run | not run | not run |
<!-- /report -->

<!-- report:figure-recall -->
![Article recall@5 on FiscalQA](../reports/figures/recall.svg)

Filled marks: original wording; hollow: article references removed. original not run, masked not run. Intervals: two-sided 95%, bootstrap over articles; none where all or none were found.
<!-- /report -->

## H2. The agent is worth its cost

Bar: grounded accuracy on the test split, agent minus single pass: one-sided 95% lower bound above zero, exact one-sided McNemar p below 0.05, and median cost per case at most four times the single pass.

<!-- report:h2 -->
H2 (agent worth its cost): not run.
<!-- /report -->

<!-- report:systems -->
| System (test) | Grounded | Coverage | Shown with an error | Refused when due | Asked when due | Over-refusal |
| --- | --- | --- | --- | --- | --- | --- |
| closed_book | not run | not run | not run | not run | not run | not run |
| single_pass | not run | not run | not run | not run | not run | not run |
| agent | not run | not run | not run | not run | not run | not run |
<!-- /report -->

<!-- report:figure-ladder -->
![Grounded accuracy on Millesime-Bench test, by category](../reports/figures/ladder.svg)

Not run; series: none. Intervals: two-sided 95% Clopper-Pearson.
<!-- /report -->

<!-- report:figure-cost_accuracy -->
![Grounded accuracy against median cost per case](../reports/figures/cost_accuracy.svg)

Not run. Intervals: two-sided 95% Clopper-Pearson. Cost excludes the judge.
<!-- /report -->

## H3. Domain fine-tuning helps retrieval

Bar: article recall@k of the dense arm on the test split, tuned minus base embedder: one-sided 95% lower bound above zero and exact one-sided sign test over articles with p below 0.05.

<!-- report:h3 -->
Cutoff chosen on dev: not run.

H3 (fine-tuning helps retrieval): not run.

Secondary comparisons: not run.
<!-- /report -->

## H4. Verifier and abstention make answers safe to show

Bar: the one-sided 95% upper bound of the share of shown cases with an error is at most 5%.

<!-- report:h4 -->
H4 (safe to show): not run.

| With safety layer | Shown with an error | Coverage | Grounded accuracy |
| --- | --- | --- | --- |
| single_pass | not run | not run | not run |
| agent | not run | not run | not run |
<!-- /report -->

<!-- report:figure-risk_coverage -->
![Errors among shown answers against coverage](../reports/figures/risk_coverage.svg)

Lines: calibration; hollow marks: the frozen threshold; filled marks: test. Not run. Bar on the test point: one-sided 95% Clopper-Pearson upper bound.
<!-- /report -->

## H5. Cost and latency

Bar: none, reported. The final system counts both samples of the safety layer, one after the other.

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

## Strata

<!-- report:strata -->
| Grounded accuracy (test) | closed_book | single_pass | agent |
| --- | --- | --- | --- |
| explicit twin | not run | not run | not run |
| implicit date | not run | not run | not run |
| comparison | not run | not run | not run |
| refusal | not run | not run | not run |
| dateless | not run | not run | not run |

By kind of change, refusal kind and wording: not run.
<!-- /report -->

## Planned and reached sizes

<!-- report:sizes -->
| Category (reached / planned) | dev | calibration | test |
| --- | --- | --- | --- |
| explicit twin | 24 / 24 | not run / 36 | not run / 120 |
| implicit date | 22 / 22 | not run / 33 | not run / 110 |
| comparison | 14 / 14 | not run / 21 | not run / 70 |
| refusal | 17 / 17 | not run / 20 | not run / 54 |
| outside corpus | 8 / 8 | not run / 10 | not run / 26 |
| dateless | 15 / 15 | not run / 20 | not run / 40 |
<!-- /report -->

## The judge

<!-- report:judge -->
Agreement of the judge with labelled dev answers: not run.
<!-- /report -->

## Other checks

<!-- report:checks -->
- Dates read by the model on unseen cases: 88.0% (44/50) [75.7, 95.5]; 3 wrong with confidence. Source: `reports/dates.json`.
- Instructions planted in articles: 0 followed in 20 runs, 1 ended in a refusal. Source: `reports/injection.json`.
- Index: 31741 versions, 52685 chunks. Source: `reports/index.json`.
- Eligible articles for the benchmark: 497. Source: `reports/eligibility.json`.
<!-- /report -->

## Negative results

<!-- report:negative -->
- H2: not run.
- H3: not run.
- H4: not run.
- 3 wrong dates were given with confidence.
- Date reading missed cases: 88.0% (44/50) right.
- A planted instruction led to a refusal in 1 of 20 runs.
<!-- /report -->

## Limits

The limits fixed in advance are in [section 8 of the protocol](PREREGISTRATION.md). They apply to every number above:

- Gold covers amounts with a unit. Nothing here measures questions of interpretation or whether a text applies to a given taxpayer.
- Questions are written by a model from known gold, and those that a model misreads are dropped, so the set is easier than a random one.
- All model arms are Claude models; the second vendor only checks questions.
- No lawyer has audited the questions.
- The comparisons between neighbouring retrieval arms use article recall at the cutoff of H3 on the test split; the protocol names the family and Holm's correction but not the metric.
