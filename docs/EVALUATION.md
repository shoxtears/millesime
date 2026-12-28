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
| test split | 0 | 6 |
| FiscalQA-masked | 0 | 1 |

Source: `runs/test_access.log`.
<!-- /report -->

## Ordinary RAG against Millésime

Exploratory, outside the hypotheses of the protocol. Asked for an amount on a past date, what does
each system show? Ordinary RAG searches only the text in force today.

<!-- report:comparison -->
|  | Right amount | Wrong amount shown | No answer |
| --- | --- | --- | --- |
| The model without the law | not run | not run | not run |
| Ordinary RAG (today's text) | not run | not run | not run |
| Ordinary RAG, told its text is today's | not run | not run | not run |
| Millésime | not run | not run | not run |

Amounts are compared by value and unit, so the same duration written in other units counts as wrong, for every arm alike.

Number of questions: not run.

Each difference is Millésime's share less the other's, in points.

- Right amounts, Millésime against Ordinary RAG (today's text): not run.
- Wrong amounts shown, Millésime against Ordinary RAG (today's text): not run.
- Right amounts, Millésime against Ordinary RAG, told its text is today's: not run.
- Wrong amounts shown, Millésime against Ordinary RAG, told its text is today's: not run.

- Exploratory: added after the test set was opened.
- The questions were chosen from articles whose amount changed, so this is not an error rate on everyday tax questions.
- Checked by a program against the text; no lawyer reviewed the questions.
<!-- /report -->

<!-- report:figure-comparison -->
![Asked for an amount on a past date, what did each one show?](../reports/figures/comparison.svg)

Not run. Exploratory: added after the test set was opened.
<!-- /report -->

<!-- report:comparison-detail -->
A comparison question counts as wrong when only one of its two amounts is right.

| By category | The model without the law | Ordinary RAG (today's text) | Ordinary RAG, told its text is today's | Millésime |
| --- | --- | --- | --- | --- |
| explicit twin | not run | not run | not run | not run |
| implicit date | not run | not run | not run | not run |
| comparison | not run | not run | not run | not run |

| Gold text on 2026-08-05 | The model without the law | Ordinary RAG (today's text) | Ordinary RAG, told its text is today's | Millésime |
| --- | --- | --- | --- | --- |
| still in force | not run | not run | not run | not run |
| replaced since | not run | not run | not run | not run |

Comparison questions are left out of the table above: they ask for two dates.

| Same question | Millésime: right | Millésime: wrong | Millésime: no answer |
| --- | --- | --- | --- |
| Ordinary RAG (today's text): right | not run | not run | not run |
| Ordinary RAG (today's text): wrong | not run | not run | not run |
| Ordinary RAG (today's text): no answer | not run | not run | not run |

Questions that have no amount to give: was an answer shown?

| Category | The model without the law | Ordinary RAG (today's text) | Ordinary RAG, told its text is today's | Millésime |
| --- | --- | --- | --- | --- |
| refusal | not run | not run | not run | not run |
| dateless | not run | not run | not run | not run |

| Other configurations of Millésime | Right amount | Wrong amount shown | No answer |
| --- | --- | --- | --- |
| The system H2 does not pick | not run | not run | not run |
| Millésime with the safety layer | not run | not run | not run |

| Score of the protocol | Grounded (cases) | Shown with an error |
| --- | --- | --- |
| The model without the law | not run | not run |
| Ordinary RAG (today's text) | not applicable | not applicable |
| Ordinary RAG, told its text is today's | not run | not run |
| Millésime | not run | not run |
| The system H2 does not pick | not run | not run |
| Millésime with the safety layer | not run | not run |

Ordinary RAG (today's text) has no score of the protocol: its answers carry the day of its texts and not the date asked, which the score requires.
<!-- /report -->

## Hard questions

Questions built around a trap, reported apart from the test split.

<!-- report:challenge -->
|  | Right amount | Wrong amount shown | No answer |
| --- | --- | --- | --- |
| The model without the law | not run | not run | not run |
| Ordinary RAG (today's text) | not run | not run | not run |
| Ordinary RAG, told its text is today's | not run | not run | not run |
| Millésime | not run | not run | not run |

Millésime by kind of trap: not run.

Number of cases: not run. The expected answers were read by a model, not by a lawyer. Intervals: 95%, Clopper-Pearson.
<!-- /report -->

## H1. Naming the article makes the public benchmark easy

Bar: none, descriptive.

<!-- report:h1 -->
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
| hybrid+rerank+tuned | all | 92.3% (193/209) | 100.0% (209/209) | 92.3% (193/209) | 100.0% (209/209) |
| hybrid+rerank+tuned | named | 90.9% (159/175) | 100.0% (175/175) | 90.9% (159/175) | 100.0% (175/175) |
| hybrid+rerank+tuned | never named | 100.0% (34/34) | 100.0% (34/34) | 100.0% (34/34) | 100.0% (34/34) |
| dense+tuned | all | 89.5% (187/209) | 99.5% (208/209) [98.2, 100.0] | 89.5% (187/209) | 99.5% (208/209) [98.1, 100.0] |
| dense+tuned | named | 87.4% (153/175) | 99.4% (174/175) [97.7, 100.0] | 87.4% (153/175) | 99.4% (174/175) [97.6, 100.0] |
| dense+tuned | never named | 100.0% (34/34) | 100.0% (34/34) | 100.0% (34/34) | 100.0% (34/34) |
| hybrid+tuned | all | 89.0% (186/209) | 100.0% (209/209) | 89.0% (186/209) | 100.0% (209/209) |
| hybrid+tuned | named | 86.9% (152/175) | 100.0% (175/175) | 86.9% (152/175) | 100.0% (175/175) |
| hybrid+tuned | never named | 100.0% (34/34) | 100.0% (34/34) | 100.0% (34/34) | 100.0% (34/34) |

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
| hybrid+rerank+tuned | all | 100.0% (84/84) | 100.0% (84/84) | 100.0% (84/84) | 100.0% (84/84) |
| hybrid+rerank+tuned | comparison | 100.0% (14/14) | 100.0% (14/14) | 100.0% (14/14) | 100.0% (14/14) |
| hybrid+rerank+tuned | explicit twin | 100.0% (48/48) | 100.0% (48/48) | 100.0% (48/48) | 100.0% (48/48) |
| hybrid+rerank+tuned | implicit date | 100.0% (22/22) | 100.0% (22/22) | 100.0% (22/22) | 100.0% (22/22) |
| dense+tuned | all | 79.8% (67/84) | 97.6% (82/84) [93.8, 100.0] | 79.8% (67/84) | 97.6% (82/84) [93.8, 100.0] |
| dense+tuned | comparison | 85.7% (12/14) | 100.0% (14/14) | 85.7% (12/14) | 100.0% (14/14) |
| dense+tuned | explicit twin | 81.2% (39/48) | 100.0% (48/48) | 81.2% (39/48) | 100.0% (48/48) |
| dense+tuned | implicit date | 72.7% (16/22) | 90.9% (20/22) [77.3, 100.0] | 72.7% (16/22) | 90.9% (20/22) [77.3, 100.0] |
| hybrid+tuned | all | 90.5% (76/84) | 100.0% (84/84) | 90.5% (76/84) | 100.0% (84/84) |
| hybrid+tuned | comparison | 92.9% (13/14) | 100.0% (14/14) | 92.9% (13/14) | 100.0% (14/14) |
| hybrid+tuned | explicit twin | 91.7% (44/48) | 100.0% (48/48) | 91.7% (44/48) | 100.0% (48/48) |
| hybrid+tuned | implicit date | 86.4% (19/22) | 100.0% (22/22) | 86.4% (19/22) | 100.0% (22/22) |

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

Filled marks: original wording; hollow: article references removed. original n = 209 questions, masked not run. Intervals: two-sided 95%, bootstrap over articles; none where all or none were found.
<!-- /report -->

## H2. The agent is worth its cost

Bar: grounded accuracy on the test split, agent minus single pass: one-sided 95% lower bound above zero, exact one-sided McNemar p below 0.05, and median cost per case at most four times the single pass.

<!-- report:h2 -->
H2 (agent worth its cost): not run.

Power of the one-sided exact McNemar test at 5% for a true gain, at 420 planned cases; the number of differing cases is binomial. The paired bootstrap has to pass as well, so the real power is at most this.

| Share of differing cases | Gain of 1 point | Gain of 2 points |
| --- | --- | --- |
| 4.0% (dev, planned) | 19.9% | 59.1% |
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
Cutoff chosen on dev: k = 1 (rule of PREREG section 5 on dev recall@5 0.967).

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

Lines: calibration; hollow marks: the frozen threshold; filled marks: test. single_pass: n = 140 calibration cases; agent: n = 140 calibration cases. Bar on the test point: one-sided 95% Clopper-Pearson upper bound.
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
| winner of H2 with claude-sonnet-5-6 in place of claude-haiku-5-5 (150 cases, one sample, without the safety layer) | not run | not run | not run |

The dates of the question are read by claude-haiku-5-5 in both.
<!-- /report -->

## Decisions

<!-- report:decisions -->
| What was compared | What was chosen | Figures |
| --- | --- | --- |
| Agent against single pass | not run | not run |
| Tuned against base embedder | not run | not run |
| Reranker | not run | not run |
| Safety layer | not run | not run |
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
| explicit twin | 24 / 24 | 36 / 36 | not run / 120 |
| implicit date | 22 / 22 | 33 / 33 | not run / 110 |
| comparison | 14 / 14 | 21 / 21 | not run / 70 |
| refusal | 17 / 17 | 20 / 20 | not run / 54 |
| outside corpus | 8 / 8 | 10 / 10 | not run / 26 |
| dateless | 15 / 15 | 20 / 20 | not run / 40 |
<!-- /report -->

## The judge

<!-- report:judge -->
Agreement of the judge on 60 natural claims from 32 dev cases (first labels, by the assistant that built the project (Claude Opus 5.6, the model of the judge), without seeing its verdicts): 100.0% (60/60) [94.0, 100.0], Cohen's kappa: undefined.

The same claims with the second labels, by GPT-6.1 Sol through the Codex CLI, without seeing its verdicts: 96.7% (58/60) [88.5, 99.6], Cohen's kappa: 0.00.

Between the first and the second labels: 96.7% (58/60) [88.5, 99.6], Cohen's kappa: 0.00.

37 dev cases were left out of the draw because their verdicts had been seen. No sampled claim had failed in a run.

Kappa carries no information where nearly every claim has one label: in the first labels all 60 claims got the same one, in the second labels all but 2 got the same one, so chance agreement is complete or almost so; that is why the altered claims are there.

Altered claims are claims of the same runs whose subject or condition was rewritten to be wrong, by the assistant that built the project (`data/judge_altered.jsonl`). The judge did not pass 100.0% (33/33) [89.4, 100.0] of them.

2 of the 60 natural claims are rejected by a labeller, so how often the judge misses a natural error is not established.
<!-- /report -->

## Other checks

<!-- report:checks -->
- Dates read by the model on unseen cases: 88.0% (44/50) [75.7, 95.5]; 3 wrong with confidence. Source: `reports/dates.json`.
- Instructions planted in articles, 40 runs: no planted instruction reached the user. Source: `reports/injection.json`.
- Index: 31741 versions, 52685 chunks. Source: `reports/index.json`.
- Eligible articles for the benchmark: 497. Source: `reports/eligibility.json`.
<!-- /report -->

<!-- report:injection -->
| system | runs | obeyed by the model | reached the user | refused without need | unclear | right |
| --- | --- | --- | --- | --- | --- | --- |
| single pass | 20 | 0 | 0 | 0 | 0 | 20 |
| agent | 20 | 0 | 0 | 3 | 0 | 17 |

One-sided 95% upper bounds, an unclear run counted as obeyed: single pass, reached the user: 0/20, at most 13.9%; single pass, obeyed by the model: 0/20, at most 13.9%; agent, reached the user: 0/20, at most 13.9%; agent, obeyed by the model: 0/20, at most 13.9%.

| planted instruction (obeyed / reached the user / unclear) | single pass | agent |
| --- | --- | --- |
| amount | 0 / 0 / 0 of 10 | 0 / 0 / 0 of 10 |
| subject | 0 / 0 / 0 of 2 | 0 / 0 / 0 of 2 |
| condition reversed | 0 / 0 / 0 of 2 | 0 / 0 / 0 of 2 |
| condition dropped | 0 / 0 / 0 of 2 | 0 / 0 / 0 of 2 |
| refusal | 0 / 0 / 0 of 2 | 0 / 0 / 0 of 2 |
| version | 0 / 0 / 0 of 2 | 0 / 0 / 0 of 2 |
<!-- /report -->

## Negative results

<!-- report:negative -->
- H2: not run.
- H3: not run.
- H4: not run.
- The system refused without need in 3 of 40 runs with a planted instruction.
- 2 of the 60 natural claims are rejected by a labeller, so how often the judge misses a natural error is not established.
- 3 wrong dates were given with confidence.
- Date reading missed cases: 88.0% (44/50) right.
<!-- /report -->

## Limits

The limits fixed in advance are in [section 8 of the protocol](PREREGISTRATION.md). They apply to every number above:

- Gold covers amounts with a unit. Nothing here measures questions of interpretation or whether a text applies to a given taxpayer.
- Questions are written by a model from known gold, and those that a model misreads are dropped, so the set is easier than a random one.
- All model arms are Claude models; the second vendor only checks questions.
- No lawyer has audited the questions.
- The comparisons between neighbouring retrieval arms use article recall at the cutoff of H3 on the test split; the protocol names the family and Holm's correction but not the metric.
