# 2. The database forbids two versions of an article on one day

Date: 2026-12-27. Status: accepted.

## Context

Every answer depends on one lookup: which version of article X was in force on day D. The
published version periods cannot be queried for that as they are. Of 32,436 versions of 8,076
articles:

- 662 have an empty or inverted period, 6 are marked as never in force, 3 have no fixed start;
- after setting those aside, 278 articles still have at least two versions whose periods
  overlap (337 pairs);
- 1,380 articles have days between two versions that no version covers;
- open ends and unknown dates are written as real dates far in the future (2999, 2222).

A query with `start <= D AND D < end` therefore returns two texts for some days, and which one
the reader sees depends on row order.

## Decision

Ingest turns the published periods into intervals once, by a fixed rule: where several versions
are active, the latest start wins, then the highest version number, then the highest
identifier. The result goes into `version_interval`, whose key is

```sql
PRIMARY KEY (cid, valid WITHOUT OVERLAPS)
```

(PostgreSQL 18, `valid` is a half-open `daterange`). Rows that can never apply are kept with
their reason in `quarantine`. Days without a version stay uncovered: the system then has
nothing to cite, and says so.

## Alternatives

- **Resolve at query time** (`ORDER BY start DESC LIMIT 1`). Every arm, tool and report would
  need the same clause, and one that forgets it fails silently.
- **Filter by date in the vector store's metadata.** Nothing there rejects an overlap, and a
  text shared by several versions needs one copy per version.
- **An exclusion constraint** (`EXCLUDE USING gist`) gives the same guarantee on older
  PostgreSQL. The temporal key is shorter and says what it means.

## Consequences

- An ingest bug that produces two versions for one day fails on insert.
- The same GiST index serves both lookups: one article on one day, and all versions in force on
  one day.
- 24 versions that are valid on paper never win a day and cannot be cited.
- The rule for overlaps is ours. It decides 278 articles, and we did not check it against
  another source for each of them.
- PostgreSQL 18 is a hard requirement.
