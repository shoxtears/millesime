# 1. Exact vector search after the date filter

Date: 2026-12-27. Status: accepted.

## Context

Every dated search looks only at the versions in force on one date. That filter is selective:
of the 52,685 distinct chunks, about 8,400 are in force on 2015-06-01. An approximate index
(HNSW in pgvector 0.8.7) walks its graph first and filters afterwards, so it either returns too
few rows or has to keep scanning.

Measured with bge-m3 vectors (`halfvec(1024)`), the 209 FiscalQA prompts on their own dates,
top 50 chunks, PostgreSQL on a Mac that was also running other jobs. The HNSW index (default
`m` and `ef_construction`) was built on a copy of the vectors in 21 s and takes 144 MB. The
planner would not use it at this size, so it was forced (`enable_seqscan` and `enable_sort`
off) and the plan checked. Reproduce with `python -m millesime.retrieval.approximate`; the
figures are in `reports/retrieval_dev.json`.

| search | recall@50 against exact (mean, lowest) | rows of 50 | p50 / p95 ms |
|---|---|---|---|
| exact, chunks in force collected first | 1, 1 | 50 | 40 / 55 |
| exact, planner's order (filter after distances) | 1, 1 | 50 | 53 / 75 |
| HNSW, `ef_search` 40, iterative scan off | 0.055, 0 | 2.8 | 1.2 / 2.4 |
| HNSW, 100, off | 0.154, 0.02 | 7.7 | 1.6 / 3.8 |
| HNSW, 200, off | 0.331, 0.02 | 16.5 | 2.9 / 5.8 |
| HNSW, 40, `relaxed_order` | 0.899, 0.70 | 50 | 12 / 33 |
| HNSW, 100, `relaxed_order` | 0.904, 0.74 | 50 | 7 / 19 |
| HNSW, 200, `relaxed_order` | 0.910, 0.74 | 50 | 7 / 17 |

## Decision

No approximate index. `chunk_embedding` is partitioned by model, the chunks in force on the
date are collected in a materialised CTE, and the distance to each of them is computed.

## Consequences

- A dense result is the true top k of the versions in force, the same on every run. Arm and
  embedder comparisons measure the models, with no index parameter to tune or to report.
- A search costs about 30 ms more than HNSW with iterative scan. That is small next to the
  embedding of the query and about 1% of a reranked search (about 4 s).
- HNSW with iterative scan loses about 1 in 10 of the true top 50 here, and without it most
  of them.
- The cost of exact search grows with the number of chunks in force. Revisit for a corpus
  several times this size, or if queries have to run concurrently at a rate the machine cannot
  serve; the comparison can be rerun as it is.
