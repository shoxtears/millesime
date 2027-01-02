# Evaluation

Every number below is written by `make report` from the runs named in `reports/confirmatory.json`; `make check-report` fails when one differs. A role without a run reads "not run".

## Protocol

<!-- report:protocol -->
[Evaluation protocol](PREREGISTRATION.md), committed as `0a6a91d`.
<!-- /report -->

## How often the closed sets were opened

Each reading is a program opening the file: retrieval runs, answer runs, second samples, scoring, and restarts after a pause.

<!-- report:access -->
| Closed set | Readings of the file | Entries from making and checking it |
| --- | --- | --- |
| test split | 25 | 6 |
| FiscalQA-masked | 9 | 1 |

Source: `runs/test_access.log`.

The assistant that built the project saw the beginning of one test question, `test-comparison-0012`, before any system ran on the set (protocol, section 9, item 9). It stays in the set.
<!-- /report -->

## Ordinary RAG against Millésime

Exploratory, outside the hypotheses of the protocol. Asked for an amount on a past date, what does
each system show? Ordinary RAG searches only the text in force today.

<!-- report:comparison -->
|  | Right amount | Wrong amount shown | No answer |
| --- | --- | --- | --- |
| The model without the law | 3.1% (13/417) | 1.9% (8/417) | 95.0% (396/417) |
| Ordinary RAG (today's text) | 12.9% (54/417) | 24.5% (102/417) | 62.6% (261/417) |
| Ordinary RAG, told its text is today's | 7.2% (30/417) | 4.8% (20/417) | 88.0% (367/417) |
| Single search of the law on that date | 94.5% (394/417) | 1.4% (6/417) | 4.1% (17/417) |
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

<!-- report:figure-comparison -->
![Asked for an amount on a past date, what did each one show?](../reports/figures/comparison.svg)

Share of 417 questions. Exploratory: added after the test set was opened.
<!-- /report -->

One example, a farm loss asked about on three dates, chosen because it shows the problem clearly:

<!-- report:example -->
| Date asked | Amount in the law | Ordinary search | Millésime |
| --- | --- | --- | --- |
| 2000-12-31 | 350 000 F | wrong: 127 677 € | 350 000 F |
| 2009-01-01 | 101 300 euros | wrong: 127 677 € | 101 300 € |
| 2024-08-08 | 125 419 € | wrong: 127 677 € | 125 419 € |

Recorded answers. The amount in the law is quoted from the text in force on that date; a program checks the quote and compares each answer with it.
<!-- /report -->

<!-- report:comparison-detail -->
A comparison question counts as wrong when only one of its two amounts is right.

| By category | The model without the law | Ordinary RAG (today's text) | Ordinary RAG, told its text is today's | Millésime |
| --- | --- | --- | --- | --- |
| explicit twin | right 9, wrong 5, no answer 226 of 240 | right 40, wrong 62, no answer 138 of 240 | right 22, wrong 9, no answer 209 of 240 | right 232, wrong 2, no answer 6 of 240 |
| implicit date | right 4, wrong 3, no answer 100 of 107 | right 14, wrong 30, no answer 63 of 107 | right 8, wrong 2, no answer 97 of 107 | right 100, wrong 0, no answer 7 of 107 |
| comparison | right 0, wrong 0, no answer 70 of 70 | right 0, wrong 10, no answer 60 of 70 | right 0, wrong 9, no answer 61 of 70 | right 68, wrong 1, no answer 1 of 70 |

| Gold text on 2026-08-05 | The model without the law | Ordinary RAG (today's text) | Ordinary RAG, told its text is today's | Millésime |
| --- | --- | --- | --- | --- |
| still in force | right 3, wrong 2, no answer 16 of 21 | right 20, wrong 0, no answer 1 of 21 | right 21, wrong 0, no answer 0 of 21 | right 21, wrong 0, no answer 0 of 21 |
| replaced since | right 10, wrong 6, no answer 310 of 326 | right 34, wrong 92, no answer 200 of 326 | right 9, wrong 11, no answer 306 of 326 | right 311, wrong 2, no answer 13 of 326 |

Comparison questions are left out of the table above: they ask for two dates.

| Same question | Millésime: right | Millésime: wrong | Millésime: no answer |
| --- | --- | --- | --- |
| Ordinary RAG (today's text): right | 52 | 1 | 1 |
| Ordinary RAG (today's text): wrong | 97 | 0 | 5 |
| Ordinary RAG (today's text): no answer | 251 | 2 | 8 |

A refusal counts as no answer, also when its explanation names an amount.

| Refused, with an amount to give | Refusals | Explanation names an amount in that unit | The right amount among them |
| --- | --- | --- | --- |
| The model without the law | 389 | 1 | 0 |
| Ordinary RAG (today's text) | 261 | 60 | 25 |
| Ordinary RAG, told its text is today's | 360 | 83 | 27 |
| Millésime | 7 | 1 | 1 |
| The single pass (not picked by H2) | 10 | 7 | 4 |

Questions that have no amount to give: was an answer shown?

| Category | The model without the law | Ordinary RAG (today's text) | Ordinary RAG, told its text is today's | Millésime |
| --- | --- | --- | --- | --- |
| refusal | shown 0, not shown 79 of 79 | shown 16, not shown 63 of 79 | shown 0, not shown 79 of 79 | shown 0, not shown 79 of 79 |
| dateless | shown 0, not shown 40 of 40 | shown 33, not shown 7 of 40 | shown 0, not shown 40 of 40 | shown 0, not shown 40 of 40 |

| Other configurations of Millésime | Right amount | Wrong amount shown | No answer |
| --- | --- | --- | --- |
| The single pass (not picked by H2) | 94.5% (394/417) | 1.4% (6/417) | 4.1% (17/417) |
| The agent with the safety layer | 1.4% (6/417) | 0.0% (0/417) | 98.6% (411/417) |

| Score of the protocol | Grounded (cases) | Shown with an error |
| --- | --- | --- |
| The model without the law | 28.6% (119/416) [24.3, 33.2] | 100.0% (17/17) [80.5, 100.0] |
| Ordinary RAG (today's text) | not applicable | not applicable |
| Ordinary RAG, told its text is today's | 29.6% (123/416) [25.2, 34.2] | 52.2% (24/46) [36.9, 67.1] |
| Millésime | 94.7% (394/416) [92.1, 96.7] | 3.1% (9/288) [1.4, 5.8] |
| The single pass (not picked by H2) | 91.3% (380/416) [88.2, 93.9] | 5.3% (15/283) [3.0, 8.6] |
| The agent with the safety layer | 29.8% (124/416) [25.4, 34.5] | 0.0% (0/5), at most 45.1% |

Ordinary RAG (today's text) has no score of the protocol: its answers carry the day of its texts and not the date asked, which the score requires.
<!-- /report -->

## Hard questions

Questions built around a trap, reported apart from the test split.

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
| regex-lookup | all | 0.0% (0/184) | 0.0% (0/184) | 0.0% (0/184) | 0.0% (0/184) |
| regex-lookup | named | 0.0% (0/160) | 0.0% (0/160) | 0.0% (0/160) | 0.0% (0/160) |
| regex-lookup | never named | 0.0% (0/24) | 0.0% (0/24) | 0.0% (0/24) | 0.0% (0/24) |
| static-dense | all | 79.9% (147/184) | 94.6% (174/184) [87.7, 98.1] | 0.0% (0/184) | 0.0% (0/184) |
| static-dense | named | 80.6% (129/160) | 94.4% (151/160) [85.9, 98.2] | 0.0% (0/160) | 0.0% (0/160) |
| static-dense | never named | 75.0% (18/24) | 95.8% (23/24) [85.0, 100.0] | 0.0% (0/24) | 0.0% (0/24) |
| bm25 | all | 85.9% (158/184) | 93.5% (172/184) [80.3, 100.0] | 85.9% (158/184) | 93.5% (172/184) [80.6, 100.0] |
| bm25 | named | 85.0% (136/160) | 92.5% (148/160) [77.5, 100.0] | 85.0% (136/160) | 92.5% (148/160) [77.5, 100.0] |
| bm25 | never named | 91.7% (22/24) | 100.0% (24/24) | 91.7% (22/24) | 100.0% (24/24) |
| dense | all | 85.9% (158/184) | 99.5% (183/184) [98.3, 100.0] | 85.9% (158/184) | 99.5% (183/184) [98.3, 100.0] |
| dense | named | 85.6% (137/160) | 99.4% (159/160) [98.0, 100.0] | 85.6% (137/160) | 99.4% (159/160) [98.0, 100.0] |
| dense | never named | 87.5% (21/24) | 100.0% (24/24) | 87.5% (21/24) | 100.0% (24/24) |
| hybrid | all | 87.5% (161/184) | 100.0% (184/184) | 87.5% (161/184) | 100.0% (184/184) |
| hybrid | named | 85.6% (137/160) | 100.0% (160/160) | 85.6% (137/160) | 100.0% (160/160) |
| hybrid | never named | 100.0% (24/24) | 100.0% (24/24) | 100.0% (24/24) | 100.0% (24/24) |
| hybrid+rerank | all | 88.0% (162/184) | 100.0% (184/184) | 88.0% (162/184) | 100.0% (184/184) |
| hybrid+rerank | named | 86.2% (138/160) | 100.0% (160/160) | 86.2% (138/160) | 100.0% (160/160) |
| hybrid+rerank | never named | 100.0% (24/24) | 100.0% (24/24) | 100.0% (24/24) | 100.0% (24/24) |
| hybrid+rerank+tuned | all | 88.0% (162/184) | 100.0% (184/184) | 88.0% (162/184) | 100.0% (184/184) |
| hybrid+rerank+tuned | named | 86.2% (138/160) | 100.0% (160/160) | 86.2% (138/160) | 100.0% (160/160) |
| hybrid+rerank+tuned | never named | 100.0% (24/24) | 100.0% (24/24) | 100.0% (24/24) | 100.0% (24/24) |
| dense+tuned | all | 89.1% (164/184) | 94.0% (173/184) [80.8, 100.0] | 89.1% (164/184) | 94.0% (173/184) [81.1, 100.0] |
| dense+tuned | named | 87.5% (140/160) | 93.1% (149/160) [78.0, 100.0] | 87.5% (140/160) | 93.1% (149/160) [78.3, 100.0] |
| dense+tuned | never named | 100.0% (24/24) | 100.0% (24/24) | 100.0% (24/24) | 100.0% (24/24) |
| hybrid+tuned | all | 88.0% (162/184) | 100.0% (184/184) | 88.0% (162/184) | 100.0% (184/184) |
| hybrid+tuned | named | 86.2% (138/160) | 100.0% (160/160) | 86.2% (138/160) | 100.0% (160/160) |
| hybrid+tuned | never named | 100.0% (24/24) | 100.0% (24/24) | 100.0% (24/24) | 100.0% (24/24) |

**Millesime-Bench test**

| Arm | Questions | Article @1 | Article @5 | Version @1 | Version @5 |
| --- | --- | --- | --- | --- | --- |
| regex-lookup | all | 0.0% (0/417) | 0.0% (0/417) | 0.0% (0/417) | 0.0% (0/417) |
| regex-lookup | comparison | 0.0% (0/70) | 0.0% (0/70) | 0.0% (0/70) | 0.0% (0/70) |
| regex-lookup | explicit twin | 0.0% (0/240) | 0.0% (0/240) | 0.0% (0/240) | 0.0% (0/240) |
| regex-lookup | implicit date | 0.0% (0/107) | 0.0% (0/107) | 0.0% (0/107) | 0.0% (0/107) |
| static-dense | all | 42.0% (175/417) | 51.3% (214/417) [45.3, 57.3] | 4.6% (19/417) | 5.0% (21/417) [3.1, 7.2] |
| static-dense | comparison | 47.1% (33/70) | 58.6% (41/70) [47.1, 70.0] | 0.0% (0/70) | 0.0% (0/70) |
| static-dense | explicit twin | 37.9% (91/240) | 46.7% (112/240) [37.5, 55.8] | 6.2% (15/240) | 7.1% (17/240) [4.2, 10.4] |
| static-dense | implicit date | 47.7% (51/107) | 57.0% (61/107) [47.7, 66.4] | 3.7% (4/107) | 3.7% (4/107) [0.9, 7.5] |
| bm25 | all | 91.6% (382/417) | 97.1% (405/417) [95.1, 98.8] | 91.6% (382/417) | 97.1% (405/417) [95.1, 98.8] |
| bm25 | comparison | 78.6% (55/70) | 95.7% (67/70) [90.0, 100.0] | 78.6% (55/70) | 95.7% (67/70) [90.0, 100.0] |
| bm25 | explicit twin | 95.4% (229/240) | 97.5% (234/240) [94.6, 99.6] | 95.4% (229/240) | 97.5% (234/240) [94.6, 99.6] |
| bm25 | implicit date | 91.6% (98/107) | 97.2% (104/107) [93.5, 100.0] | 91.6% (98/107) | 97.2% (104/107) [93.5, 100.0] |
| dense | all | 85.9% (358/417) | 97.4% (406/417) [95.7, 98.8] | 85.9% (358/417) | 97.4% (406/417) [95.7, 98.8] |
| dense | comparison | 78.6% (55/70) | 92.9% (65/70) [85.7, 98.6] | 78.6% (55/70) | 92.9% (65/70) [85.7, 98.6] |
| dense | explicit twin | 86.7% (208/240) | 98.3% (236/240) [96.7, 99.6] | 86.7% (208/240) | 98.3% (236/240) [96.7, 99.6] |
| dense | implicit date | 88.8% (95/107) | 98.1% (105/107) [95.3, 100.0] | 88.8% (95/107) | 98.1% (105/107) [95.3, 100.0] |
| hybrid | all | 91.1% (380/417) | 97.8% (408/417) [96.2, 99.3] | 91.1% (380/417) | 97.8% (408/417) [96.2, 99.3] |
| hybrid | comparison | 82.9% (58/70) | 95.7% (67/70) [90.0, 100.0] | 82.9% (58/70) | 95.7% (67/70) [90.0, 100.0] |
| hybrid | explicit twin | 92.9% (223/240) | 98.3% (236/240) [96.2, 100.0] | 92.9% (223/240) | 98.3% (236/240) [95.8, 100.0] |
| hybrid | implicit date | 92.5% (99/107) | 98.1% (105/107) [95.3, 100.0] | 92.5% (99/107) | 98.1% (105/107) [95.3, 100.0] |
| hybrid+rerank | all | 95.4% (398/417) | 99.3% (414/417) [98.3, 100.0] | 95.4% (398/417) | 99.3% (414/417) [98.3, 100.0] |
| hybrid+rerank | comparison | 88.6% (62/70) | 97.1% (68/70) [92.9, 100.0] | 88.6% (62/70) | 97.1% (68/70) [92.9, 100.0] |
| hybrid+rerank | explicit twin | 97.5% (234/240) | 100.0% (240/240) | 97.5% (234/240) | 100.0% (240/240) |
| hybrid+rerank | implicit date | 95.3% (102/107) | 99.1% (106/107) [97.2, 100.0] | 95.3% (102/107) | 99.1% (106/107) [97.2, 100.0] |
| hybrid+rerank+tuned | all | 95.4% (398/417) | 99.3% (414/417) [98.3, 100.0] | 95.4% (398/417) | 99.3% (414/417) [98.3, 100.0] |
| hybrid+rerank+tuned | comparison | 88.6% (62/70) | 97.1% (68/70) [92.9, 100.0] | 88.6% (62/70) | 97.1% (68/70) [92.9, 100.0] |
| hybrid+rerank+tuned | explicit twin | 97.5% (234/240) | 100.0% (240/240) | 97.5% (234/240) | 100.0% (240/240) |
| hybrid+rerank+tuned | implicit date | 95.3% (102/107) | 99.1% (106/107) [97.2, 100.0] | 95.3% (102/107) | 99.1% (106/107) [97.2, 100.0] |
| dense+tuned | all | 87.1% (363/417) | 98.1% (409/417) [96.6, 99.3] | 87.1% (363/417) | 98.1% (409/417) [96.7, 99.3] |
| dense+tuned | comparison | 80.0% (56/70) | 94.3% (66/70) [88.6, 98.6] | 80.0% (56/70) | 94.3% (66/70) [88.6, 98.6] |
| dense+tuned | explicit twin | 88.3% (212/240) | 99.2% (238/240) [97.9, 100.0] | 88.3% (212/240) | 99.2% (238/240) [97.9, 100.0] |
| dense+tuned | implicit date | 88.8% (95/107) | 98.1% (105/107) [95.3, 100.0] | 88.8% (95/107) | 98.1% (105/107) [95.3, 100.0] |
| hybrid+tuned | all | 91.8% (383/417) | 98.6% (411/417) [97.3, 99.5] | 91.8% (383/417) | 98.6% (411/417) [97.3, 99.5] |
| hybrid+tuned | comparison | 81.4% (57/70) | 97.1% (68/70) [92.9, 100.0] | 81.4% (57/70) | 97.1% (68/70) [92.9, 100.0] |
| hybrid+tuned | explicit twin | 94.6% (227/240) | 98.8% (237/240) [97.1, 100.0] | 94.6% (227/240) | 98.8% (237/240) [97.1, 100.0] |
| hybrid+tuned | implicit date | 92.5% (99/107) | 99.1% (106/107) [97.2, 100.0] | 92.5% (99/107) | 99.1% (106/107) [97.2, 100.0] |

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
| regex-lookup to static-dense | +42.0 points | change in article recall@1; two-sided exact sign test over articles, Holm-adjusted p = 0.0000 | 297 |
| static-dense to bm25 | +49.6 points | change in article recall@1; two-sided exact sign test over articles, Holm-adjusted p = 0.0000 | 297 |
| bm25 to dense | -5.8 points | change in article recall@1; two-sided exact sign test over articles, Holm-adjusted p = 0.0482 | 297 |
| dense to hybrid | +5.3 points | change in article recall@1; two-sided exact sign test over articles, Holm-adjusted p = 0.0035 | 297 |
| hybrid to hybrid+rerank | +4.3 points | change in article recall@1; two-sided exact sign test over articles, Holm-adjusted p = 0.0122 | 297 |
| hybrid+rerank to hybrid+rerank+tuned | +0.0 points | change in article recall@1; two-sided exact sign test over articles, Holm-adjusted p = 1.0000 | 297 |
<!-- /report -->

<!-- report:figure-recall -->
![Article recall@5 on FiscalQA](../reports/figures/recall.svg)

Filled marks: original wording; hollow: article references removed. original n = 209 questions, masked n = 184 questions. Intervals: two-sided 95%, bootstrap over articles; none where all or none were found.
<!-- /report -->

## H2. The agent is worth its cost

Bar: grounded accuracy on the test split, agent minus single pass: one-sided 95% lower bound above zero, exact one-sided McNemar p below 0.05, and median cost per case at most four times the single pass.

<!-- report:h2 -->
H2 (agent worth its cost): **supported**. The agent is grounded on more cases and its median cost is within the bar. Grounded: agent 394/416, single pass 380/416; difference 3.4%, one-sided 95% lower bound 1.4% (paired bootstrap), exact McNemar p = 0.0047; median cost 1.86 times the single pass.

| Both grounded | Only the agent | Only the single pass | Neither | Cases that differ |
| --- | --- | --- | --- | --- |
| 374 | 20 | 6 | 16 | 6.2% (26/416) |

Power of the one-sided exact McNemar test at 5% for a true gain, at 416 cases; the number of differing cases is binomial. The paired bootstrap has to pass as well, so the real power is at most this.

| Share of differing cases | Gain of 1 point | Gain of 2 points |
| --- | --- | --- |
| 4.0% (dev) | 19.7% | 58.7% |
| 6.2% (test) | 15.6% | 42.8% |
<!-- /report -->

<!-- report:systems -->
| System (test) | Grounded | Coverage | Shown with an error | Refused when due | Asked when due | Over-refusal |
| --- | --- | --- | --- | --- | --- | --- |
| closed_book | 28.6% (119/416) [24.3, 33.2] | 5.7% (17/297) [3.4, 9.0] | 100.0% (17/17), at most 100.0% | 100.0% (79/79) [95.4, 100.0] | 100.0% (40/40) [91.2, 100.0] | 94.3% (280/297) [91.0, 96.6] |
| single_pass | 91.3% (380/416) [88.2, 93.9] | 95.3% (283/297) [92.2, 97.4] | 5.3% (15/283), at most 8.0% | 100.0% (79/79) [95.4, 100.0] | 100.0% (40/40) [91.2, 100.0] | 4.7% (14/297) [2.6, 7.8] |
| agent | 94.7% (394/416) [92.1, 96.7] | 97.0% (288/297) [94.3, 98.6] | 3.1% (9/288), at most 5.4% | 100.0% (79/79) [95.4, 100.0] | 100.0% (40/40) [91.2, 100.0] | 3.0% (9/297) [1.4, 5.7] |
<!-- /report -->

<!-- report:figure-ladder -->
![Grounded accuracy on Millesime-Bench test, by category](../reports/figures/ladder.svg)

n = 416 test cases; series: closed_book, single_pass, agent, agent with safety layer. Intervals: two-sided 95% Clopper-Pearson.
<!-- /report -->

<!-- report:figure-cost_accuracy -->
![Grounded accuracy against median cost per case](../reports/figures/cost_accuracy.svg)

n = 416 test cases. Intervals: two-sided 95% Clopper-Pearson. Cost excludes the judge.
<!-- /report -->

## H3. Domain fine-tuning helps retrieval

Bar: article recall@k of the dense arm on the test split, tuned minus base embedder: one-sided 95% lower bound above zero and exact one-sided sign test over articles with p below 0.05.

<!-- report:h3 -->
Cutoff chosen on dev: k = 1 (rule of PREREG section 5 on dev recall@5 0.967).

H3 (fine-tuning helps retrieval): **insufficient evidence**. No gain is shown, but the data do not rule one out. Article recall@1 over 297 articles (417 questions): tuned 86.5%, base 85.5%; difference 1.0%, one-sided 95% lower bound -1.7% (bootstrap over articles), exact sign test p = 0.3776. The tuned embedder does not ship. It ships if H3 is supported and, on the shipped arm, its article recall@k does not fall: each article's questions averaged first, every article with equal weight, and a tie ships.

| Secondary (no verdict) | Difference | One-sided 95% bounds | Articles |
| --- | --- | --- | --- |
| hybrid | +0.3 points | [-1.3, +2.0] | 297 |
| hybrid+rerank | +0.0 points | [+0.0, +0.0] | 297 |
| fiscalqa masked | +10.0 points | [+3.3, +18.3] | 30 |
| single date | +0.9 points | [-2.0, +4.0] | 227 |
| comparison | +1.4 points | [-5.7, +8.6] | 70 |
<!-- /report -->

## H4. Verifier and abstention make answers safe to show

Bar: the one-sided 95% upper bound of the share of shown cases with an error is at most 5%.

<!-- report:h4 -->
H4 (safe to show), agent with the safety layer: **insufficient evidence**. 0 of 5 shown cases have an error (0.0%, one-sided 95% upper bound 45.1%, bar 5.0%), at a coverage of 1.7% of 297 answerable cases.

| With safety layer | Shown with an error | Coverage | Grounded accuracy |
| --- | --- | --- | --- |
| single_pass | 3.8% (9/239), at most 6.5% | 80.5% (239/297) [75.5, 84.8] | 81.5% (339/416) [77.4, 85.1] |
| agent | 0.0% (0/5), at most 45.1% | 1.7% (5/297) [0.5, 3.9] | 29.8% (124/416) [25.4, 34.5] |
<!-- /report -->

<!-- report:figure-risk_coverage -->
![Errors among shown answers against coverage](../reports/figures/risk_coverage.svg)

Lines: calibration; hollow marks: the frozen threshold; filled marks: test. single_pass: n = 140 calibration cases; single_pass on test: n = 239 shown cases; agent: n = 140 calibration cases; agent on test: n = 5 shown cases. Bar on the test point: one-sided 95% Clopper-Pearson upper bound.
<!-- /report -->

## H5. Cost and latency

Bar: none, reported. The final system counts both samples of the safety layer, one after the other.

<!-- report:h5 -->
| Configuration | Median cost per case | Median latency per case | p95 latency per case | Median latency per question | p95 latency per question | Cases |
| --- | --- | --- | --- | --- | --- | --- |
| closed_book | 0.00071 USD | 5.35 s | 11.04 s | 4.19 s | 7.56 s | 416 |
| single_pass | 0.00116 USD | 11.41 s | 30.91 s | 7.99 s | 22.69 s | 416 |
| agent | 0.00216 USD | 27.18 s | 52.78 s | 19.39 s | 47.65 s | 416 |
| single_pass with safety layer (two samples) | 0.00233 USD | 22.65 s | 61.29 s | - | - | 416 |
| agent with safety layer (two samples) | 0.00424 USD | 53.89 s | 101.36 s | - | - | 416 |
| winner of H2 with claude-sonnet-5-6 in place of claude-haiku-5-5 (150 cases, one sample, without the safety layer) | not run | not run | not run | - | - | not run |

The dates of the question are read by claude-haiku-5-5 in both.

A case with two questions counts both in its latency per case. Recorded latency is that of the successful model call only, without retries and waits, so a live answer can take longer.
<!-- /report -->

<!-- report:figure-steps -->
![Most of the time is search, and nearly all of a search is the reranker](../reports/figures/steps.svg)

Mean recorded seconds per question by step, n = 536 test questions. Steps under 2% of a system's time are joined as other. Search is 71% for the single search and 74% for the agent. On development questions a search took a median of 4.1 s with the reranker and 0.12 s without it: nearly all of a search is the reranker.
<!-- /report -->

## Single search first, agent when needed

Exploratory: replayed once from stored runs, on a test set that had already been opened. The rule and
its conditions are in [decision record 8](adr/0008-single-search-first.md).

<!-- report:route -->
Replayed from stored runs, without a model call: the single dated search answers first, and the agent runs only when that search refuses, gives no answer, or its answer fails the program check. Right, wrong and no answer are over the questions that have an amount.

| Development split | Right | Wrong | No answer | Cases fully right | Cases with an error | Median per question | p95 per question | Median per case | Median cost per question |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Single search | 96.4% (81/84) | 2.4% (2/84) | 1.2% (1/84) | 97.0% (97/100) | 2.0% (2/100) | 6.91 s | 16.21 s | 9.35 s | 0.00089 USD |
| Agent | 95.2% (80/84) | 2.4% (2/84) | 2.4% (2/84) | 95.0% (95/100) | 3.0% (3/100) | 19.84 s | 34.15 s | 23.57 s | 0.00177 USD |
| Route | 95.2% (80/84) | 2.4% (2/84) | 2.4% (2/84) | 97.0% (97/100) | 1.0% (1/100) | 8.75 s | 31.51 s | 12.99 s | 0.00100 USD |

28 of 124 questions went on to the agent: 25 where the single search refused, 0 where it gave no answer, 3 where its answer failed the program check. Of 100 cases, 2 are fully right with the route and not with the agent alone, and 0 the other way round. An error is in 0 cases only with the route, in 2 only with the agent and in 1 with both (exact McNemar p = 0.50).

| Calibration split | Right | Wrong | No answer | Cases fully right | Cases with an error | Median per question | p95 per question | Median per case | Median cost per question |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Single search | 93.7% (118/126) | 1.6% (2/126) | 4.8% (6/126) | 92.1% (129/140) | 2.9% (4/140) | 5.95 s | 12.72 s | 8.09 s | 0.00088 USD |
| Agent | 92.1% (116/126) | 1.6% (2/126) | 6.3% (8/126) | 92.1% (129/140) | 2.1% (3/140) | 16.36 s | 28.61 s | 20.20 s | 0.00168 USD |
| Route | 95.2% (120/126) | 1.6% (2/126) | 3.2% (4/126) | 93.6% (131/140) | 2.9% (4/140) | 7.66 s | 25.10 s | 11.13 s | 0.00103 USD |

36 of 176 questions went on to the agent: 33 where the single search refused, 0 where it gave no answer, 3 where its answer failed the program check. Of 140 cases, 3 are fully right with the route and not with the agent alone, and 1 the other way round. An error is in 1 cases only with the route, in 0 only with the agent and in 3 with both (exact McNemar p = 1.00). The errors only the route makes, a case may have several: 1 a wrong version or quote.

| Test split | Right | Wrong | No answer | Cases fully right | Cases with an error | Median per question | p95 per question | Median per case | Median cost per question |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Single search | 94.5% (394/417) | 1.4% (6/417) | 4.1% (17/417) | 91.3% (380/416) | 3.6% (15/416) | 7.99 s | 22.69 s | 11.41 s | 0.00093 USD |
| Agent | 95.9% (400/417) | 0.7% (3/417) | 3.4% (14/417) | 94.7% (394/416) | 2.2% (9/416) | 19.39 s | 47.65 s | 27.18 s | 0.00181 USD |
| Route | 96.6% (403/417) | 1.0% (4/417) | 2.4% (10/417) | 94.0% (391/416) | 3.4% (14/416) | 8.96 s | 40.87 s | 14.64 s | 0.00107 USD |

98 of 536 questions went on to the agent: 89 where the single search refused, 0 where it gave no answer, 9 where its answer failed the program check. Of 416 cases, 6 are fully right with the route and not with the agent alone, and 9 the other way round. An error is in 9 cases only with the route, in 4 only with the agent and in 5 with both (exact McNemar p = 0.27). The errors only the route makes, a case may have several: 7 a condition of another case or against the text, 2 a wrong version or quote, 7 a claim the quoted text does not support. Exploratory: this set was already opened.

| Hard questions | Right | Wrong | No answer | Cases fully right | Cases with an error | Median per question | p95 per question | Median per case | Median cost per question |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Single search | 74.1% (20/27) | 7.4% (2/27) | 18.5% (5/27) | 73.3% (22/30) | 10.0% (3/30) | 7.58 s | 13.81 s | 7.58 s | 0.00101 USD |
| Agent | 88.9% (24/27) | 7.4% (2/27) | 3.7% (1/27) | 83.3% (25/30) | 6.7% (2/30) | 21.10 s | 32.64 s | 21.10 s | 0.00230 USD |
| Route | 85.2% (23/27) | 11.1% (3/27) | 3.7% (1/27) | 80.0% (24/30) | 13.3% (4/30) | 9.43 s | 36.32 s | 9.43 s | 0.00134 USD |

8 of 30 questions went on to the agent: 8 where the single search refused, 0 where it gave no answer, 0 where its answer failed the program check. Of 30 cases, 1 are fully right with the route and not with the agent alone, and 2 the other way round. An error is in 2 cases only with the route, in 0 only with the agent and in 2 with both (exact McNemar p = 0.50). The errors only the route makes, a case may have several: 1 a condition of another case or against the text, 1 a wrong or unreadable amount, 1 a claim the quoted text does not support. Exploratory: this set was already opened.
<!-- /report -->

## Checking the claim of another assistant

Exploratory. The MCP tool `check_claim` compares an article, a date, a quote and an amount with the
text in force that day. Here it reads the stored claims of ordinary search.

<!-- report:claims -->
The claim check run over the claims of stored answers, without a model call, each on the date the gold asks about. A claim rejected for its quote and its amount is counted under both. Caught and false alarms are over questions with a gold amount. A claim is checked on the date whose gold amount it states, otherwise on any date asked, so on a question about several dates an amount of one date given for another passes. A claim stands only if the quote itself states the amount. It cannot be judged when the quote is too short, when the amount stands elsewhere in the article, when the quote or the amount is only in the editor's note, or when the amount cannot be read for certain, as a bare number in a table. Not confirmed means rejected or not judged.

| Development split | Claims checked | Rejected | Quote absent | Amount not stated | No version that day | Cannot judge | Wrong answers caught | False alarms on right answers | Wrong answers with a claim not confirmed | Right answers with a claim not confirmed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Single dated search (control) | 100.0% (97/97) | 1.0% (1/97) | 1.0% (1/97) | 0.0% (0/97) | 0.0% (0/97) | 1.0% (1/97) | 0.0% (0/2) | 1.2% (1/81) | 50.0% (1/2) | 1.2% (1/81) |

Single dated search (control), on questions with one date, caught 0.0% (0/2) and false alarms 1.5% (1/67); on questions with several dates, caught no case (0/0) and false alarms 0.0% (0/14).

Not judged: whether the amount answers the question, whether the article is the right one, and its conditions, exceptions and transitional rules.

| Test split | Claims checked | Rejected | Quote absent | Amount not stated | No version that day | Cannot judge | Wrong answers caught | False alarms on right answers | Wrong answers with a claim not confirmed | Right answers with a claim not confirmed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ordinary RAG (today's text) | 75.8% (157/207) | 75.8% (119/157) | 68.8% (108/157) | 48.4% (76/157) | 6.4% (10/157) | 0.6% (1/157) | 94.1% (96/102) | 40.7% (22/54) | 94.1% (96/102) | 42.6% (23/54) |
| Ordinary RAG, told its text is today's | 100.0% (55/55) | 27.3% (15/55) | 27.3% (15/55) | 18.2% (10/55) | 0.0% (0/55) | 1.8% (1/55) | 50.0% (10/20) | 16.7% (5/30) | 50.0% (10/20) | 20.0% (6/30) |
| Single dated search (control) | 100.0% (469/469) | 0.2% (1/469) | 0.0% (0/469) | 0.2% (1/469) | 0.0% (0/469) | 1.7% (8/469) | 16.7% (1/6) | 0.0% (0/394) | 50.0% (3/6) | 1.5% (6/394) |

Ordinary RAG (today's text), on questions with one date, caught 98.9% (91/92) and false alarms 40.7% (22/54); on questions with several dates, caught 50.0% (5/10) and false alarms no case (0/0). Ordinary RAG, told its text is today's, on questions with one date, caught 90.9% (10/11) and false alarms 16.7% (5/30); on questions with several dates, caught 0.0% (0/9) and false alarms no case (0/0). Single dated search (control), on questions with one date, caught 20.0% (1/5) and false alarms 0.0% (0/329); on questions with several dates, caught 0.0% (0/1) and false alarms 0.0% (0/65).

Not judged: whether the amount answers the question, whether the article is the right one, and its conditions, exceptions and transitional rules. Exploratory: this set was already opened.
<!-- /report -->

## Decisions

<!-- report:decisions -->
| What was compared | What was chosen | Figures |
| --- | --- | --- |
| Agent against single pass | agent | H2 supported. agent: grounded 94.7% (394/416), median cost 0.00216 USD, median latency 27.18 s, p95 latency 52.78 s; single pass: grounded 91.3% (380/416), median cost 0.00116 USD, median latency 11.41 s, p95 latency 30.91 s |
| Tuned against base embedder | base | H3 insufficient evidence. Right article among the first 1: tuned 86.5%, base 85.5% |
| Reranker | with reranker | Right version among the first 5 on test: without 97.8% (408/417), with 99.3% (414/417) |
| Safety layer | off | H4 insufficient evidence. without: shown with an error 3.1% (9/288), coverage 97.0% (288/297), median cost 0.00216 USD, median latency 27.18 s, p95 latency 52.78 s; with: shown with an error 0.0% (0/5), coverage 1.7% (5/297), median cost 0.00424 USD, median latency 53.89 s, p95 latency 101.36 s |
<!-- /report -->

## Strata

<!-- report:strata -->
| Grounded accuracy (test) | closed_book | single_pass | agent |
| --- | --- | --- | --- |
| explicit twin | 0.0% (0/120) [0.0, 3.0] | 85.8% (103/120) [78.3, 91.5] | 91.7% (110/120) [85.2, 95.9] |
| implicit date | 0.0% (0/107) [0.0, 3.4] | 87.9% (94/107) [80.1, 93.4] | 91.6% (98/107) [84.6, 96.1] |
| comparison | 0.0% (0/70) [0.0, 5.1] | 91.4% (64/70) [82.3, 96.8] | 95.7% (67/70) [88.0, 99.1] |
| refusal | 100.0% (79/79) [95.4, 100.0] | 100.0% (79/79) [95.4, 100.0] | 100.0% (79/79) [95.4, 100.0] |
| dateless | 100.0% (40/40) [91.2, 100.0] | 100.0% (40/40) [91.2, 100.0] | 100.0% (40/40) [91.2, 100.0] |

| Grounded accuracy (test) | closed_book | single_pass | agent |
| --- | --- | --- | --- |
| change kind: amount | 0.0% (0/181) [0.0, 2.0] | 86.7% (157/181) [80.9, 91.3] | 93.4% (169/181) [88.7, 96.5] |
| change kind: duration | 0.0% (0/41) [0.0, 8.6] | 92.7% (38/41) [80.1, 98.5] | 92.7% (38/41) [80.1, 98.5] |
| change kind: restated in euros | 0.0% (0/75) [0.0, 4.8] | 88.0% (66/75) [78.4, 94.4] | 90.7% (68/75) [81.7, 96.2] |
| refusal kind: a | 100.0% (36/36) [90.3, 100.0] | 100.0% (36/36) [90.3, 100.0] | 100.0% (36/36) [90.3, 100.0] |
| refusal kind: b | 100.0% (26/26) [86.8, 100.0] | 100.0% (26/26) [86.8, 100.0] | 100.0% (26/26) [86.8, 100.0] |
| refusal kind: c | 100.0% (17/17) [80.5, 100.0] | 100.0% (17/17) [80.5, 100.0] | 100.0% (17/17) [80.5, 100.0] |
| wording: 1 | 30.7% (114/371) [26.1, 35.7] | 91.4% (339/371) [88.0, 94.0] | 95.1% (353/371) [92.4, 97.1] |
| wording: 2 | 11.1% (5/45) [3.7, 24.1] | 91.1% (41/45) [78.8, 97.5] | 91.1% (41/45) [78.8, 97.5] |
<!-- /report -->

## Planned and reached sizes

<!-- report:sizes -->
| Category (reached / planned) | dev | calibration | test |
| --- | --- | --- | --- |
| explicit twin | 24 / 24 | 36 / 36 | 120 / 120 |
| implicit date | 22 / 22 | 33 / 33 | 107 / 110 |
| comparison | 14 / 14 | 21 / 21 | 70 / 70 |
| refusal | 17 / 17 | 20 / 20 | 53 / 54 |
| outside corpus | 8 / 8 | 10 / 10 | 26 / 26 |
| dateless | 15 / 15 | 20 / 20 | 40 / 40 |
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
- H3: insufficient evidence. No gain is shown, but the data do not rule one out.
- H4: insufficient evidence. The observed error share is within 5 % but its upper bound is not.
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
- The main test holds amounts, rates and periods that changed cleanly between two versions. Only a small share of the articles has such a change. Exceptions, transitional rules and answers that need a second article are covered only by the hard questions.
- Claude models wrote and answered the questions, and one of the two that checked them was a Claude model too. The set leans towards what they understand.
- The order of events (protocol first, then questions, then runs) can be seen in the commits and in `runs/test_access.log`. This is evidence of order and no proof against cheating, because the authors control the repository.
- The faults that the date test found were fixed afterwards and not measured again on new questions.
- In the injection test no draft obeyed a planted instruction, so the defences behind the model were not put to the test there; scripted obedient replies in the unit tests do that. A false amount in the stored law itself can be quoted and passes the check: the corpus has to be trusted.
- The two samples of the safety layer share one reading of the date, so their agreement cannot reveal a wrong date. The code refuses a layer fitted for another model, prompt or retriever, and does not notice a changed index.
- Nothing stands between the reader and a wrong answer that passes the check by program, because the safety layer is off.
- The texts end on 2026-08-05 and leave out administrative doctrine and case law.
- The API and the MCP server are for local use: they check no identity and have no limit per client.
- By default a live question and its replies stay in memory until it is answered and are not written to disk. Live mode starts only in the configuration that was evaluated and with a complete index.
