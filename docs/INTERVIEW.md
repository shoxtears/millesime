# Hard questions about this project

Short answers, each with the file that backs it. All results of the test set are in the
[evaluation report](EVALUATION.md).

## The problem

**1. Why is an ordinary RAG system wrong here?**
It indexes today's text. Ask how much other income a farmer could have in 2000, in 2009 and in
2024 before a farm loss could no longer be deducted from it, and it gives today's 127 677 € each
time, with a real quote from the right article, so nothing looks broken. The law of those days said
350 000 F, 101 300 € and 125 419 €. I chose that example because it is clear. On 417 questions from
articles whose amount changed, the same search gave no answer 261 times, a wrong amount 102 times
and the right one 54 times; Millésime gave no answer 14 times, 3 wrong amounts and 400 right ones.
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
confident. The faults found were fixed afterwards and not measured again on new questions. No date
in the question means the system asks.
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
In the evaluation a judge model looks for that. In the product nothing does, since the safety
layer is off (question 8).
Proof: [ADR 3](adr/0003-verifier-without-a-model.md), [`answer/verifier.py`](../src/millesime/answer/verifier.py).

**6. Why no GraphRAG? Law is full of references.**
The questions need one passage from one version, and hybrid search with a reranker already finds it:
the right article is first for 95.4% of the test questions and among the first five for 99.3%. A
graph would have to exist once per date, and a summary written by a model cannot be quoted as law.
Proof: [ADR 5](adr/0005-no-graph-rag.md).

**7. What does the agent do that a single call does not?**
It plans queries, judges whether the passages are enough, searches again at most twice, checks
its answer with the verifier and gets one repair. Every exit is bounded: calls, cost, searches.
Whether this is worth its price was a hypothesis with a bar fixed in advance (H2), and it held:
394 of 416 cases fully right against 380, for 1.86 times the cost per case. The gain is small and
the agent is slower: 27 seconds at the median for a case against 11.
Proof: [`agent/graph.py`](../src/millesime/agent/graph.py), [ADR 4](adr/0004-agent-or-single-pass.md),
[H2 in the report](EVALUATION.md).

**8. How do you decide when to stay silent?**
By three rules: with no date it asks, with passages it judges lacking after its last search it
refuses, and an answer that still fails the check by program after one repair is withheld. I also
built a statistical layer: a small logistic regression over the reranker's score and lead, the
confidence of the date, whether a repair was needed, and whether a second sample gives the same
answer. It failed. The agent made only 13 errors for it to learn from. Together the five signals
did not beat a constant, so the rule fixed in the code kept the best single one, the reranker's
score, and it pointed the wrong way. On the test set the layer let through 5 of the 297 answers
that exist. It is off, and 9 of the 288 answers shown without it had an error.
Proof: [`abstain/`](../src/millesime/abstain), [ADR 4](adr/0004-agent-or-single-pass.md),
[H4 in the report](EVALUATION.md).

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
the code, a review by tax lawyers of a sample of answers, monitoring of the refusal rate, and
access control: the API and the MCP server are built for one machine and check no identity. The
safety layer would come back only with real corrections to learn from, and would be calibrated again
whenever the model, a prompt or the index changes. The code refuses a layer fitted for another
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
once. The retrieval results of the test split had been seen when the comparison was asked for; no
answer had been. Two choices favour the other side: only the amount counts, not the version or the
date, which ordinary RAG cannot get right, and a second arm is told the validity dates of its
passages.
One thing favours us and stands beside the figure: the questions come from articles whose amount
changed, so this is not the error rate on everyday tax questions.
Proof: section 9, items 13 and 14, of the [protocol](PREREGISTRATION.md).

**22. Where does it break?**
On transitional rules, which keep the old amount for cases that began before a certain date. Of the
27 hard questions with an amount to give it got 24 right; the other three are all of this kind, out
of six. Once the paragraph was in front of the model and it quoted the general rule, once the
paragraph of a long article was not among the passages, and once the article was not found.
Ordinary search got 16 of the 27 right and showed one wrong amount against our two: many of these
amounts have not changed since. I saw these failures after the runs and changed nothing, because
the set would then no longer measure anything.
Proof: [hard questions in the report](EVALUATION.md), [dataset card](dataset-card.md).
