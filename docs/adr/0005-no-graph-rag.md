# 5. No GraphRAG

Date: 2026-12-27. Status: accepted.

## Context

French tax law is full of references: 4,630 of the 5,866 articles in force on 2024-01-01
mention another article by number. That suggests a graph, and GraphRAG (entities and relations
extracted by a model, communities summarised by a model) is the usual proposal.

The questions this system answers are of another kind: what did the law say, on this date, on
this point. They need one passage from one version, quoted.

## Decision

No knowledge graph. Hybrid search inside the versions in force on the date, then a reranker.

## Why

- **Finding the article is not the bottleneck.** On the 84 article lookups of the development
  split, hybrid search has the right article in its first five results every time, and the
  reranker puts it first every time (`reports/retrieval_dev.json`). On the test split, measured
  after this decision, the right article is first for 95.4% of 417 questions and in the first five
  for 99.3%.
- **Time would multiply the graph.** Entities and relations change with each version. The
  corpus holds 31,741 versions that apply on some day, in 52,685 distinct chunks (58 million
  characters). Each would have to go through a model, and each summary would need its own
  period of validity.
- **A summary cannot be cited.** The verifier accepts only words that stand in the law
  (record 3). Text written by a model over several articles is what it is there to reject.

## Consequences

- Every question of the main benchmark is answerable from one article, so it says nothing about
  questions that need several (a rate in one, its exception in another).
- Added 2026-12-28: eight of the hard questions have their amount in a second article. The agent
  gave the right amount on all eight, without a graph. Eight questions show that it can be done
  and not how often it fails; some of them are easy to find by their own words
  ([dataset card](../dataset-card.md)).
- If such questions become the goal, the first step is cheaper than GraphRAG: parse the
  references, which are written in a regular form, into a table with the same validity ranges,
  and let the agent follow them.
