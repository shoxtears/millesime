# 6. One article gives one benchmark case

Date: 2026-12-27. Status: accepted.

## Context

The benchmark asks for amounts, rates and periods that changed. A program finds them, so that
the right answer never depends on a model. Of 8,076 articles, 5,487 have at least two versions
that applied, and 918 of those have an amount replaced by another. The filters that keep a
question unambiguous (the amount occurs once, no other clause limits it, both versions lasted
at least 31 days, no near-copy elsewhere, and so on) leave 497 articles
(`reports/eligibility.json`).

Those 497 articles hold 13,660 eligible changes. Several questions per article would give a
benchmark of thousands.

## Decision

An article contributes one case, in one split. An explicit-date case asks the same question on
two dates and counts once: it is right only if both halves are right.

## Why

- **Questions about one article are not independent.** They share the passage, the vocabulary
  and the way a system fails on them. Counting them separately narrows the confidence
  intervals without adding evidence.
- **It keeps the splits apart.** An article seen in development or in the training of the
  embedder cannot return in the test.
- FiscalQA shows the problem: 209 scored questions, 33 articles. Its intervals here are
  bootstrapped over articles, and they are wide.

## Consequences

- The benchmark is small, and the number of articles sets the limit. Differences of a few
  points between two systems will stay undecided, and the report says so instead of ranking
  them.
- The questions cover what changed cleanly. Articles with entangled conditions are left out by
  the filters, so results here are likely better than on law as a whole.
- One question can be wrong without affecting others, which makes errors in the benchmark
  cheap to remove.
