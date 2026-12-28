# 4. The agent, and no safety layer

Date: 2026-12-28. Status: accepted.

## Context

Two systems share the date reader, the search, the model and the verifier. The single pass
searches once and answers. The agent plans its queries, judges whether the passages are enough,
searches again at most twice, and repairs an answer once. An agent costs more and is harder to
run, so it had to earn its place against a bar set before the benchmark existed: more cases fully
right, by two tests that both have to pass, at no more than four times the median cost
(H2 in the [protocol](../PREREGISTRATION.md)).

On top of either system can stand a safety layer: a second answer is drawn, and a small model
trained on development questions and on FiscalQA withholds what looks risky. Its bar (H4) was that
at most 5% of the shown answers have an error, on the upper bound and not on the observed share.

## Decision

Ship the agent. Leave the safety layer switched off.

## Why

- **The agent is right more often.** It was fully right on 394 of the 416 test cases, the single
  pass on 380. They differ on 26 cases: the agent alone is right on 20, the single pass alone on 6
  (exact one-sided McNemar p = 0.0047; lower bound of the gain 1.4 points).
- **The price is inside the bar.** The median test case costs 1.86 times as much, a fraction of a
  cent for both systems. It is slower: 27 seconds at the median for a case against 11, on a laptop
  that also runs the search models.
- **The safety layer withholds nearly everything.** With it the agent shows 5 of 297 answerable
  cases. None of the 5 is wrong, which proves nothing at that size. The cause was known before the
  test set was opened (section 9, item 10, of the protocol): the layer had 13 errors to learn from
  and learned noise.
- **The layer of the single pass misses the bar as well**, less badly: 9 errors in 239 shown
  answers, an upper bound of 6.5%, while it hides a fifth of the answerable cases.

## Consequences

- Nothing stands between a wrong answer that passes the verifier and the reader. On the test set
  9 of the 288 shown answers had an error. Most of them left out or misread a condition, which a
  program cannot see.
- The gain is about one case in thirty. If latency matters more than that, the single pass is a
  sound choice: it is one setting, and it has been measured on the same questions.
- A useful safety layer needs more errors to learn from, which means harder questions. That is
  work for real use, where refusals and corrections can be collected.

Figures: [evaluation report](../EVALUATION.md), sections H2 and H4, and
[`reports/results.json`](../../reports/results.json).
