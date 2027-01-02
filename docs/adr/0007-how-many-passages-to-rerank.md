# 7. Forty passages are reranked, eight would do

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
  the effect on them is unknown. It has to be measured on questions no one has used yet, before it
  is served.
- The time holds for one laptop. The number of passages read does not depend on the machine.

Figures: [`reports/adaptive_rerank.json`](../../reports/adaptive_rerank.json).
