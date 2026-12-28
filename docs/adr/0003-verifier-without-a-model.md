# 3. Citations are checked by a program

Date: 2026-12-27. Status: accepted.

## Context

An answer about tax law is dangerous when it looks right: a real quote from the version of
another year, or a correct quote beside a wrong amount. A second model can be asked to check
the first, but it shares its weaknesses, costs a call per answer, and gives an opinion that
cannot be reproduced.

Most of what can go wrong here is decidable. The model answers in a schema: each claim carries
a version identifier, a date, a verbatim quote, a value with its unit, and the condition under
which it holds.

## Decision

`millesime.answer.verifier` checks every claim against the store, without a model:

- the version exists and is in force on the date of the claim;
- that date is one the question asks about, and a comparison has a claim for each date;
- the quote appears word for word in the version and is long enough to mean something;
- the amount and its unit are in the quote;
- numbers and dates in the subject and the condition come from the text or the question.

In the agent a violation goes back to the model once, in words; if the repaired answer still has
one, the agent refuses. The single pass does not check itself. The API runs the same checks on the
answer of either system before it is shown, and withholds one that has a violation.

## Consequences

- The check is free, takes the same decision every time and can be tested case by case.
- It needs only the answer and the store, so the API holds both systems to one rule.
- It cannot see meaning. A claim with the right quote, amount and date passes even if it names
  the wrong taxpayer. In the evaluation an LLM judge looks for that. In the product nothing does:
  the layer that should have was measured and is off (record 4).
- It trusts the corpus. If someone alters the text of an article, a quote of the altered text
  passes.
- It is stricter than a reader: an amount in a table whose line has no unit, or an amount
  written with "mille", is rejected although it is right.
