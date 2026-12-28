# Hard questions about this project

Short answers, each with the file that backs it. Results of the test set are in the
[evaluation report](EVALUATION.md) and are not repeated here.

## The problem

**1. Why is an ordinary RAG system wrong here?**
It indexes today's text. Ask it above what other income a farmer could no longer deduct a farm
loss in 2000, in 2009 and in 2024, and it gives today's 127 677 € each time, with a real quote
from the right article, so nothing looks broken. The law of those days said 350 000 F,
101 300 € and 125 419 €. How often this happens on the test set, also for a version that is told
on which dates its passages apply, is in the report.
Proof: [`demo/example_law.json`](../demo/example_law.json), [`demo/recorded.json`](../demo/recorded.json),
[comparison in the report](EVALUATION.md).

**2. Why not add a date filter to a vector store?**
Because the published periods overlap. After removing the empty ones, 278 articles still have
two versions that claim the same day. A filter returns both, and row order decides which one
the reader sees. We settle this once at ingest, and a temporal primary key makes the database
refuse a second version for a day.
Proof: [ADR 2](adr/0002-temporal-primary-key.md), [`migrations/0001_store.sql`](../migrations/0001_store.sql).

**3. How does the system know which date matters?**
Rules read dates that are written out, and only in contexts we listed. For the rest a model
names the words and their role ("three months after the notification of 12 April 2009"), and
the program computes the date. On 50 unseen questions 44 were right, and 3 of the 6 misses were
confident. No date in the question means the system asks.
Proof: [`src/millesime/dates/`](../src/millesime/dates), [`reports/dates.json`](../reports/dates.json).

## Design

**4. Why exact vector search? Everyone uses HNSW.**
The date filter keeps about one chunk in six. HNSW walks its graph first and filters after, so
with default settings it returned 2.8 of 50 rows; with iterative scans it reached 90% of the
exact result. Exact search over the filtered rows takes 40 ms at the median. At 50,000 chunks
the index buys nothing and costs recall. ADR 1 says when to look again.
Proof: [ADR 1](adr/0001-exact-vector-search.md).

**5. Why does no model check the citations?**
What can be decided should be decided by code: is the version in force on that day, is the
quote in the text word for word, does the quote contain the amount. That is free, repeatable
and testable. What it cannot see is meaning, for example a right quote for the wrong taxpayer.
That is left to the abstention gate in the product and to a judge in the evaluation.
Proof: [ADR 3](adr/0003-verifier-without-a-model.md), [`answer/verifier.py`](../src/millesime/answer/verifier.py).

**6. Why no GraphRAG? Law is full of references.**
The questions need one passage from one version, and hybrid search with a reranker already puts
the right article first on every development case. A graph would have to exist once per date,
and a summary written by a model cannot be quoted as law.
Proof: [ADR 5](adr/0005-no-graph-rag.md).

**7. What does the agent do that a single call does not?**
It plans queries, judges whether the passages are enough, searches again at most twice, checks
its answer with the verifier and gets one repair. Every exit is bounded: calls, cost, searches.
Whether this is worth its price was a hypothesis with a bar fixed in advance (H2).
Proof: [`agent/graph.py`](../src/millesime/agent/graph.py), [H2 in the report](EVALUATION.md).

**8. How do you decide when to stay silent?**
A small logistic regression reads the reranker's score and lead, the confidence of the date,
the verifier, and whether a second sample gives the same answer. The threshold is chosen on a
separate calibration split and then frozen. The second sample is paid for, and the cost figures
include it. One weakness: both samples share one reading of the date, so their agreement cannot
reveal a wrong date.
Proof: [`abstain/`](../src/millesime/abstain), section 5 of the [protocol](PREREGISTRATION.md).

## Evaluation

**9. You wrote the benchmark yourself. Why should I believe it?**
The gold answer never comes from a model: a program finds an amount that was replaced between
two versions and records version, amount and span. A model only words the question. Two models
from different vendors must then answer it from the gold text, and both must reject five rival
passages. No check uses our retriever, agent or verifier. No lawyer has audited it, and we say
so wherever it is described.
Proof: [dataset card](dataset-card.md), [`reports/bench_validation.json`](../reports/bench_validation.json).

**10. Does that filter not make the set easy?**
Yes, easier than a random one. Questions that a model misread or found ambiguous are gone, and
Claude models write, check and answer. The protocol lists this as a limit. Development results
are near the ceiling for the same reason, which is why comparisons are paired and the report
may say "insufficient evidence".
Proof: section 8 of the [protocol](PREREGISTRATION.md).

**11. Why so few cases?**
Of 8,076 articles 497 have a change clean enough for a question with one right answer. They
hold 13,660 changes, so thousands of questions were possible, but questions on one article fail
together and would only make the intervals look narrow. One article gives one case.
Proof: [ADR 6](adr/0006-one-article-one-case.md), [`reports/eligibility.json`](../reports/eligibility.json).

**12. What stops you from tuning on the test set?**
The protocol, with metrics, bars and statistics, was committed before a question existed. The
test file opens only through a function that logs time, commit, file hash and reason.
Configurations are listed in a committed file before the run, and each runs once. This is
evidence of order, not proof against cheating: we control the repository.
Proof: [protocol](PREREGISTRATION.md), [`agent/confirmatory.py`](../src/millesime/agent/confirmatory.py),
`runs/test_access.log`.

**13. Why two tests for one hypothesis?**
With few cases that differ, a paired bootstrap accepts noise: three better and none worse passes
it, while McNemar's exact test gives p = 0.125. Both must pass.
Proof: [`evals/decisions.py`](../src/millesime/evals/decisions.py).

**14. An LLM judges the answers. Who judges the judge?**
It judges little: amount, unit, date, version and quote are scored by a program. For the rest it
was compared with two sets of 60 labels, one by the assistant that built the project and one by
a model from another vendor: 60 and 58 agreements. Almost every claim was right, so agreement
says little and kappa is useless here. We therefore altered 33 correct claims to be wrong, and
the judge caught all 33. No person labelled anything.
Proof: [`reports/judge.json`](../reports/judge.json), [`evals/judge_check.py`](../src/millesime/evals/judge_check.py).

**15. What does "0 errors in 250 answers" mean to you?**
That the true rate is below about 1.2% with 95% confidence. The bar of H4 is on that upper
bound, not on the observed share, and coverage is always reported beside it, because a system
that refuses everything makes no errors.
Proof: [`evals/binomial.py`](../src/millesime/evals/binomial.py).

## Running it

**16. How do you keep an experiment from burning money?**
The worst-case price of a call is reserved in a ledger before the call is sent, and the call is
refused if the sum would pass the cap. Replies are stored by request, so a rerun costs nothing.
The cost of a large stage was projected from measured tokens before it started.
Proof: [`llm/ledger.py`](../src/millesime/llm/ledger.py).

**17. What about prompt injection in the documents?**
Twenty planted instructions, each tried on both systems. They ask for a false amount, another
taxpayer, a reversed or dropped condition, a refusal, or the rule of another year. In the 40 runs
the model never did what the instruction asked, not even in a draft; the agent refused three
times without need. The sample is small: none in 20 runs of a system still allows a true rate of
up to 14%.
The defence behind the model is structural: the answer is a schema, and a quote must exist in the
stored text. These runs did not put it to the test, because no draft obeyed; scripted obedient
replies in the tests do. If someone changes the law text itself, a false amount in it can be
quoted and passes, so the corpus has to be trusted.
Proof: [`reports/injection.json`](../reports/injection.json), [`api/injection.py`](../src/millesime/api/injection.py).

**18. How can the demo run without a key?**
It replays recorded outcomes. The database, the version timeline, the diff and the verifier are
live, so a recorded answer is still checked against the store each time it is shown.
Proof: [`demo/`](../demo), [`api/recorded.py`](../src/millesime/api/recorded.py).

**19. What would production need that this lacks?**
A daily feed from Légifrance instead of a frozen corpus, administrative doctrine (BOFiP) beside
the code, a review by tax lawyers of a sample of answers, monitoring of the refusal rate and of
the gate's calibration as questions drift, and access control: the API and the MCP server are
built for one machine and check no identity. The gate must be calibrated again
whenever the model, a prompt or the index changes. The code refuses a gate fitted for another
model, prompt or retriever; it does not notice a changed index, so that step rests on a person.
Proof: [`abstain/gate.py`](../src/millesime/abstain/gate.py).

**20. What would you do differently?**
Look for a harder source of questions first. The filters that make gold certain also remove the
entangled articles where systems fail, so both systems come close to the ceiling and small
differences cannot be shown. I added 30 hard questions late (exceptions, transitional rules,
answers in a second article, false premises), but a model wrote them and a model read their
answers against the law. I would rather have a smaller set written by practitioners from real
cases.
Proof: section 8 of the [protocol](PREREGISTRATION.md), [dataset card](dataset-card.md).

**21. You added the comparison with ordinary RAG after opening the test set. Is that fair?**
It is exploratory and labelled so: it decides none of the hypotheses. Arms, measure and
statistics were written down before any answer to a test question was read, and each arm ran
once. Two choices favour the other side: only the amount counts, not the version or the date,
which ordinary RAG cannot get right, and a second arm is told the validity dates of its passages.
One thing favours us and stands beside the figure: the questions come from articles whose amount
changed, so this is not the error rate on everyday tax questions.
Proof: section 9, items 13 and 14, of the [protocol](PREREGISTRATION.md).
