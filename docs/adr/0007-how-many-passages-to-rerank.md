# 7. Forty passages are reranked, eight find the right version too

Date: 2026-12-28. Status: accepted, with a change proposed for the next evaluation.

## Context

The reranker is the slowest part of a search. It reads the question beside each of the 40 passages
that word search and vector search bring, and a search takes 3.4 seconds at the median on a laptop.
The idea was to let it stop early: read the first passages, and go on only while the best score is
not yet clear. Nine policies were compared, four with a fixed depth (0, 8, 16, 40) and five that
stop at a threshold.

The rule was fixed before the scores were computed: among the policies that never lose a right
version from first place, take the one that reads the fewest passages; between equals, the fixed
depth.

## Result

| Passages read | Right version still first, dev | Median time of a search |
| --- | --- | --- |
| 40 (served) | 84 of 84 | 3.4 s |
| 16 | 84 of 84 | 1.6 s |
| 8 | 84 of 84 | 1.0 s |
| 0 (no reranker) | 77 of 84 | not timed |

These times come from a separate timing run. The 4.1 seconds in the README come from the earlier
comparison with and without the reranker.

- **The adaptive policies bring nothing.** The cheapest of them reads 8 passages on average, as
  many as the fixed depth of 8, and the others read more.
- **Eight is enough on the calibration questions too.** No right version there loses first
  place (116 of 116), and 2 of 125 fall out of the first eight.

## Decision

No adaptive reranking. The served system keeps 40, because every published result was measured with
40.

## Consequences

- A search could be about three times faster. The answers were not run again with 8 passages, so
  the effect on them is unknown (see the count below). It has to be measured on questions no one has
  used yet, before it is served.
- The time holds for one laptop. The number of passages read does not depend on the machine.

## Would the answers change? The rule, written before the count

Added 2027-01-02. The ranking of the right version says little about the eight passages the model
reads. So every stored run of the agent and of the single search on the development and calibration
questions (240 cases, first sample) is run again with 16 and with 8 passages read, and with the
stored replies only. A prompt that is the same gets the reply it got before. The first prompt
without a stored reply marks the question as changed. No model is called.

- **Control:** with 40 passages the stored runs must come back. A question that does not is left out
  and counted.
- **Not worse without a paid run:** a smaller number of passages passes if, at the worst, it loses
  one point. That is the case when at most 2 of the 240 cases are fully right today and hold a
  changed question, taking each such answer as lost.
- **Otherwise undecided.** More changed cases do not show that 16 or 8 is worse. They show that the
  answers have to be paid for and measured.
- **Whatever the count, 40 stays served** until a run on questions no one has used confirms the
  change: at most one point fewer cases fully right, and no more cases with an error.

## The count

300 questions in 240 cases. With 40 passages every stored run came back, for both systems.

| | 16 passages | 8 passages |
| --- | --- | --- |
| Agent, questions changed | 246 of 300 | 252 of 300 |
| Single search, questions changed | 199 of 300 | 244 of 300 |
| Agent, cases fully right today that hold a changed question (limit 2) | 179 | 182 |
| Median time saved per search | 1.8 s | 2.4 s |

**Undecided at both depths, so 40 stays.** The right version keeps first place, but the passages
behind it are others, and the model reads all eight. This does not say that the answers get worse.

While the program first ran, a review found that its text and this rule named a changed question in
different words. The program was corrected to this rule and started again. The case it concerned,
another prompt with a stored reply and the same answer, never came up.

**What a confirmation would cost.** It needs new questions, the agent run at 40 and at the smaller
depth, and the judge. At the prices paid so far that is about 3 cents a case, half of it for writing
and checking the question: some 13 dollars for 416 cases. But 416 cases can only show a clear loss.
If the two depths differ on as many cases as the route and the agent did (15 of 416), showing with
80% probability that no more than one point is lost takes about 2,200 cases, some 70 dollars.

Figures: [`reports/adaptive_rerank.json`](../../reports/adaptive_rerank.json) and
[`reports/depth_replay.json`](../../reports/depth_replay.json).
