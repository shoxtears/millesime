# 8. Single search first, the agent when it is needed

Date: 2027-01-02. Status: measured, not served. The rule was fixed on development and calibration
questions and committed before the replay on the test questions and on the hard questions, which
was made once.

## Context

Every question pays for the agent ([record 4](0004-agent-or-single-pass.md)): about 27 seconds at
the median for a test case against 11 for a single dated search. On most questions both show the
same amount. The agent can help where the single search finds nothing or quotes something wrong,
and both can be seen without knowing the right answer.

## Rule

1. The date is read once.
2. The single dated search answers.
3. Its answer is final when it asks for a missing date, or when it gives amounts and the program
   check finds no fault.
4. When it refuses, gives no usable reply, or fails the check, the agent runs, and what the agent
   returns is final.

There is no threshold to tune and no other rule was tried. The second sample of each run was looked
at too, and gave the same picture.

## How it is measured

Both systems answered every question in stored runs. The replay takes, for each question, the
stored result of the system the rule picks. An escalated question costs both runs, less the second
reading of the date. No model is called. The first sample of each run is used, as in every
published result.

## On development and calibration questions

| | Development: single | agent | route | Calibration: single | agent | route |
| --- | --- | --- | --- | --- | --- | --- |
| Right amount | 81 of 84 | 80 | 80 | 118 of 126 | 116 | 120 |
| Wrong amount | 2 | 2 | 2 | 2 | 2 | 2 |
| Cases with an error | 2 of 100 | 3 | 1 | 4 of 140 | 3 | 4 |
| Cases fully right | 97 of 100 | 95 | 97 | 129 of 140 | 129 | 131 |
| Median seconds per question | 6.9 | 19.8 | 8.8 | 5.9 | 16.4 | 7.7 |
| 95th percentile, seconds | 16.2 | 34.2 | 31.5 | 12.7 | 28.6 | 25.1 |

About one question in five goes on to the agent.

## What would speak for serving it

Written before the replay on the test questions. All three should hold there:

- no more cases with an error than the agent has;
- at most four cases fully right fewer than the agent has (one point of 416);
- a median time per question at least a third lower.

On the calibration questions the first condition is already missed: 4 cases with an error against 3.

Two things weaken this test. The set was opened before, and the results of both systems on it were
published when this rule was written. Of 417 questions the single search has 394 right amounts and
the agent 400. Of 416 cases the single search has 380 fully right and 15 with an error, the agent
394 and 9. So the route has to remove at least 6 of the 15 errors to meet the first condition.
The result is exploratory, and it is published whichever way it goes.

The hard questions are replayed once as well. The agent earned most there, and the rule has a known
blind spot: an answer of the single search that is wrong but well quoted passes the check and never
reaches the agent. The access log covers the test file only, so the reason for the replay of the hard
questions is kept in `reports/route.json`.

## Result

| | Test: single | agent | route | Hard: single | agent | route |
| --- | --- | --- | --- | --- | --- | --- |
| Right amount | 394 of 417 | 400 | 403 | 20 of 27 | 24 | 23 |
| Wrong amount | 6 | 3 | 4 | 2 | 2 | 3 |
| Cases with an error | 15 of 416 | 9 | 14 | 3 of 30 | 2 | 4 |
| Cases fully right | 380 of 416 | 394 | 391 | 22 of 30 | 25 | 24 |
| Median seconds per question | 8.0 | 19.4 | 9.0 | 7.6 | 21.1 | 9.4 |
| 95th percentile, seconds | 22.7 | 47.6 | 40.9 | 13.8 | 32.6 | 36.3 |
| Cost of all questions, USD | 0.50 | 0.95 | 0.68 | 0.03 | 0.07 | 0.05 |

On the test questions 98 of 536 went on to the agent: 89 refusals and 9 failed checks. Two of the
three conditions hold: 3 cases fully right fewer than the agent, and a median time 54% lower. The
first does not: 14 cases with an error against 9. The blind spot is the cause. The program check
sees whether a quote and an amount stand in the law of the day. Of the 17 test questions where the
single search showed an error, 14 passed it.

## Decision

The agent stays. The route saves about ten seconds at the median and a quarter of the cost, and
pays with 5 more cases in 416 that show an error. In tax law a wrong amount shown costs more than
a wait. The route would fit where a person reads every answer against the quoted article.

To be reconsidered with a check that also asks whether the quoted passage answers the question,
measured on new questions.
