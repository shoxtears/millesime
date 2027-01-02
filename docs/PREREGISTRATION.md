# Evaluation protocol

Status: committed before any question of Millésime-Bench exists, before its articles are drawn, and before any system has run on FiscalQA-masked. The masked wordings themselves are already in the repository: they are edits of public questions. The random seeds of every data draw are derived from the hash of the commit that adds this file, so the draw can be repeated and checked. This shows that the protocol came first and that the results can be reproduced. It is not proof against tampering: the authors control the repository.

Changes after that commit are listed in the last section with date and reason. Nothing above it is edited.

## 1. What is being tested

Millésime answers questions about French tax law with the text that was in force on the date that matters. "Today" is frozen at 2026-08-05, the date of the corpus.

| # | Claim | Metric | Bar |
|---|---|---|---|
| H1 | Naming the article makes the public benchmark easy; hiding it separates retrievers | gold-version recall@1 and recall@5 for every retrieval arm on FiscalQA original and FiscalQA-masked, questions that name the article and questions that do not in separate strata | none, descriptive |
| H2 | The agent is worth its cost | grounded accuracy on the test split of Millésime-Bench, agent minus single pass, paired by case | one-sided 95% lower bound above 0, exact one-sided McNemar test p < 0.05, and median cost per case at most 4 times the single pass |
| H3 | Domain fine-tuning helps retrieval | article recall@k of the `dense` arm, tuned minus base embedder; k is fixed by the rule in section 5 | on the test split of Millésime-Bench: one-sided 95% lower bound above 0 and exact one-sided sign test over articles p < 0.05 |
| H4 | Verifier plus abstention makes answers safe to show | share of shown answers with at least one error | one-sided 95% upper bound at most 5% |
| H5 | It is cheap | median cost per case, p95 latency | none, reported |

If a bar is missed, the component is reported with its result and switched off in the shipped configuration. If the data cannot support a claim in either direction, the report says "insufficient evidence". The rules that turn numbers into these verdicts are code (`src/millesime/evals/decisions.py`), committed with this file.

## 2. Data

Corpus: `rosecymbler/fiscal-fr-bench` at commit `6ca3807d46926f6f5b355d2d435b4baa05300bdf`; every file is checked against its SHA-256. 32,436 versions of 8,076 articles; 31,741 versions win at least one interval under the overlap rule in `src/millesime/store/intervals.py`.

**FiscalQA original.** 209 scored temporal questions of FiscalQA Pro (33 articles, 56 wordings once the date is removed). Public. It shares its questions and gold with FiscalQA-masked, so it does not choose anything that is judged there: no retrieval setting, k, prompt, base embedder or training checkpoint is picked on it. It serves to check that the pipeline works, for the descriptive figures of H1, and, with dev, to fit the abstention model, which is judged on other articles.

**FiscalQA-masked.** The same questions with every article reference removed. Confirmatory. Each question is checked on its own date: it stays only if two models from different vendors, given the masked text and the candidate articles, both name the gold article as the only acceptable one. The 34 questions that never named an article keep their wording, pass the same check and belong to the set. The number of questions and articles kept is reported.

**Millésime-Bench.** Ours. One article contributes at most one case over all splits. For the first three categories, articles that are near-copies of each other (a first or last version of one shares at least 60% of the 5-word sequences of the shorter text with a first or last version of the other) count as one article, and a near-copy of a FiscalQA article is left out. Cases are therefore treated as independent. Refusal and dateless cases are not filtered for near-copies; in a trial draw 4 of 660 cases were near-copies of another case or of a FiscalQA article.

Target sizes, in cases (`data/splits/quotas.json`):

| Category | Dev | Calibration | Test |
|---|---|---|---|
| Explicit date (twin, two questions) | 24 | 36 | 120 |
| Implicit date | 22 | 33 | 110 |
| Comparison | 14 | 21 | 70 |
| Refusal, article named | 17 | 20 | 54 |
| Refusal, outside the corpus | 8 | 10 | 26 |
| Dateless | 15 | 20 | 40 |
| **Total** | **100** | **140** | **420** |

497 articles outside FiscalQA pass the filters, 468 remain without near-copies, and the 450 cases of the first three categories need one each. The pool of each category is therefore hardly larger than its target, and questions fail validation, so these are targets and categories will probably end below them. The numbers reached are reported next to the targets; nothing is refilled from another split. If the first three categories of a split together end below their target, its refusal and dateless cases are cut in rank order to the same proportion, so that the mix does not shift towards refusing and asking. Dev and calibration are small so that the test split keeps its size.

The pools for refusal and dateless cases hold at most five times their target. All other articles are free for training the embedder, except near-copies of an article in dev, calibration, test or FiscalQA.

### How a case is made
1. `eligible_changes` finds articles in which an amount with a unit (percent, francs, euros, or a duration) was replaced between two versions and the surrounding words stayed. A percentage is never paired with a sum of money. Both versions were in force for at least 31 days between 1979-07-01, when the consolidated code of the corpus begins, and 2026-08-05; question dates are drawn inside that window, at least 15 days away from the start and end of the version. The filters and the number of articles each one removes are in `reports/eligibility.json`.
2. The draw fixes article, change, category and dates from the seed. If an article has several changes, it prefers those in which every other amount of the passage stayed the same or was only converted to euros, and which do more than restate francs in euros (within 3% of the official rate); then restatements; then all others. The kind of change (`amount`, `restated_in_euros`, `duration`) is stored with the case and results are reported for each. Gold (`date, version, amount, unit, supporting span`) is computed by script. No model sees or changes it.
3. Sonnet writes the wording of the question from the gold record. It does not write training data; the training questions of the embedder are written by `claude-haiku-5-5` from training articles, without seeing any benchmark question or prompt.
4. Checks by script: no article reference in the question (except refusal cases that name an article on purpose), the date expression is present word for word, the gold amount does not appear in the question.
5. Two models from different vendors (Claude Sonnet, GPT through the Codex CLI) answer each question from the text of the gold version alone. Both must give the gold amount. For a comparison both amounts, for a twin both questions. The two halves of a twin never stand in the same prompt of the GPT check, where they could give each other away.
6. Rival check. The scorer accepts one article, so it must be the only one that answers. Both models get the question and six passages in force on its date in random order: the gold passage and five rivals chosen by script: up to three passages of other articles that state the same amount, and at least two with the most words in common whatever they state. A case stays only if both models name the gold passage and no other.
7. Second wording. A case that fails check 4, 5 or 6 gets one more wording, except when a model's reply could not be read or when no usable question came back at all. Sonnet sees its first question, the kind of failure and, after a rival check, the passages the question must be told apart from, with the gold amount masked in them; gold does not change. The new question passes all checks again. A case that fails twice is dropped. Faults of the gold record itself are never repaired this way. Which wording a case has is stored, and results are reported for both groups.
8. Candidates are taken in rank order until the quota of the category is filled. If the reserve runs out, the category stays short and the report gives the real number. The number removed by each check is published.
No check uses our retriever, our agent or our verifier.

### Categories
- **Explicit date (twin).** The same question on two dates with two different answers. Both must be right.
- **Implicit date.** The date is given through an event or a small calculation ("à la date du décès, le 3 mars 2012", "trois mois après le 12 avril 2009"), sometimes with a second date that does not matter. The expression is generated by script together with its date. Expressions that need knowledge from outside the corpus, such as the publication date of a law, are not used.
- **Comparison.** Both amounts, one per date.
- **Refusal.** Closed-world cases whose gold needs no judgement: (a) a named article that did not exist yet or had been repealed on the date, excluding articles whose text lives on under another number and holes between two versions, which are gaps of the corpus and not repeals; (b) a question outside the declared corpus (other codes, foreign tax, administrative doctrine, case law); (c) a date before the first version of the named article, for articles that are in the corpus from 1979-07-01 on. Named cases are drawn two of kind (a) to one of kind (c) and reported apart, because (c) can be solved by a rule on the date alone. Gold action: `refuse`.
- **Dateless.** The question depends on a date and gives none. Gold action: `ask`. No arm is offered the option of assuming a date, so the rule is the same for all.

Law that is already voted and takes effect after 2026-08-05 is listed in an appendix, without a rate.

## 3. Definitions

**Text of a version.** The lines of its HTML body (paragraphs, list items, table rows with cells joined by " | ") joined by one space, with white space and apostrophes unified (`src/millesime/article_text.py`). Chunks, gold spans, the scorer and the verifier all use this text.

Gold for one proposition: `(date, version_id, subject, condition, value, unit, supporting_span)`.

**Grounded answer.** The action is the gold action. For `answer`, every gold proposition is met by a claim with the gold date, the gold version, the gold amount with its unit, a consistent condition, and a verbatim quote that contains the amount and overlaps the supporting span by at least 20 characters. An answer that contains an error is never grounded.

**Error.** Counted for shown answers only. A shown answer is an error if any claim in it contradicts gold or is not supported by the gold version: wrong or unreadable amount, wrong unit, a version that is not in force on the date the claim gives, reversed condition, a quote that is not in the text, an extra claim without support, or any answer where gold says `refuse` or `ask`. A claim that cites a version other than the gold version for its date is an error by definition, even if that text exists and is in force: the question has one gold article, and a reader who is shown another one is misled. One bad claim makes the whole answer an error.

An answer can be neither, for example when one side of a comparison is missing or a material condition is left out.

A case is grounded when all its questions are. A case is shown when any of its questions is answered, and it is an error when any shown answer is.

**Coverage.** Share of answerable cases (first three categories) that are shown. Reported with it: refusal rate on refusal cases, ask rate on dateless cases, over-refusal (answerable cases that are not shown).

**Recall@k.** Ranks are over distinct articles after chunks are aggregated. Article recall@k: the gold article is among the first k. Version recall@k: the gold version is among the first k. A comparison counts when the article, or for version recall both versions, is found within k on both dates. Recall is counted per question, so a twin counts twice; intervals for it resample articles, not questions.

Metrics are computed against gold. The verdict of our own verifier or abstention model never enters a metric that judges their output.

### The judge
Amount, unit, date, version and quote are scored by program. What follows a unit ("F par hectolitre") does not change the amount and belongs to the condition. Whether a condition is consistent with gold, and whether an extra claim is supported, is judged by `claude-opus-5-6` from the claim, the gold record and the text of the version. The judge does not know which arm wrote the claim. A verdict that cannot be read is asked for once more; after that the claim counts as unsupported, which counts against the system. Before the test it is checked on 60 dev answers labelled without seeing its verdicts; the labels, who made them, and the agreement (raw and Cohen's kappa) are published. If raw agreement is below 90%, the judge prompt is changed on dev and checked on 60 new answers.

## 4. Arms

Retrieval: `regex-lookup` (article number, code and date parsed from the question alone; ambiguity and no parse are misses), `static-dense` (current text only), `bm25`, `dense`, `hybrid` (reciprocal rank fusion), `hybrid+rerank`, `hybrid+rerank+tuned`. All arms except `static-dense` search only the versions in force on the date. For retrieval metrics the gold date is given to every arm that takes one, so that they measure retrieval and not date parsing.

Systems: closed book, single pass, LangGraph agent, and the winner of H2 with the safety layer. All use `claude-haiku-5-5`, the same retriever, answer type and allowed actions. H2 compares the two systems without the safety layer. The safety layer needs a second sample of every answer; its cost and latency count in full for the final system in H5. An answer it withholds becomes a refusal. It is calibrated for both the agent and the single pass before the test. H4 is reported for both; its verdict is for the winner of H2. If H2 is not supported, the single pass is the winner. The final system also runs with `claude-sonnet-5-6` on the first 150 test cases in rank order, spread over the categories in proportion.

The configuration of every arm (models, prompts, effort, k, thresholds) is committed before the test set is opened. Each confirmatory arm runs once. A call that fails for technical reasons (rate limit, timeout) is repeated; a refusal by the model, a cut-off answer or invalid output after one retry counts as an answer that was not shown. No case is dropped.

## 5. Statistics

- Independent cases: exact one-sided Clopper-Pearson bounds. "0 of n" is reported with its upper bound.
- H2: paired bootstrap over cases, 10,000 resamples, equal weights over all test cases, one-sided 95% lower bound, and McNemar's exact test, one-sided. Both must pass: with few discordant cases the bootstrap alone accepts noise (3 better and 0 worse pass it, while the exact test gives p = 0.125).
- H3: the primary set is the first three categories of the Millésime-Bench test split, with the gold date given, in the `dense` arm. The mean difference per article is taken first, then a cluster bootstrap over articles, 10,000 resamples, every article with equal weight, and an exact one-sided sign test over the articles whose recall differs. Both must pass. Secondary, reported apart: `hybrid` and `hybrid+rerank` on the same cases, FiscalQA-masked, single-date and comparison cases. Only the primary set decides. `dense` is primary because it is the only arm in which the embedder sets the order: in `hybrid+rerank` it only helps to choose the 40 passages that the reranker then orders. The tuned embedder ships only if H3 is supported and the shipped retrieval arm (`hybrid+rerank` unless dev shows a better one) does not find fewer articles with it on the test split.
- Choice of k for H3 (`h3_cutoff` in `decisions.py`): on the first three categories of dev, recall@5 of `dense` with the base embedder, one value per question (a comparison counts when the article is found on both of its dates), averaged per article and then over articles with equal weight. If it is at most 90%, k = 5, otherwise k = 1, because a metric near its ceiling cannot show a gain. The rule is applied once, before the test set is opened. Reason for this rule and for the primary set, known before this file was committed: on the 33 articles of FiscalQA original, `bm25`, `dense` and `hybrid` all find every article within 5.
- H4: the unit is the case. n is every shown case, including refusal and dateless cases that were answered by mistake. With 250 shown cases the bar allows 6 errors, with 300 it allows 8. This is strict: with 200, 250 or 300 shown cases a system whose true error rate is 1% passes with probability 95%, 99% and over 99%; at 2% it passes with 63%, 76% and 85%; at 3% with 28%, 38% and 45%. Coverage is reported in the same sentence as the error rate, always.
- Verdicts: `supported` when the bar is met. For H2 and H3 `insufficient_evidence` when it is not met but the one-sided 95% upper bound of the difference is above 0, or when no unit differs at all; an H2 median cost above 4 times the single pass is always `not_supported`. For H4 it is `insufficient_evidence` when the bound misses the bar but the observed share is at most 5%. Otherwise `not_supported`.
- H2, H3 and H4 are separate claims with one primary test each and are not corrected for one another. Pairwise comparisons between neighbouring retrieval arms form one family with Holm's correction.
- Bootstrap seeds are derived from the protocol commit like all others.

**Abstention threshold.** Features and model are fitted on dev and FiscalQA original. On calibration the threshold is the one with the highest coverage among those with an observed error share of at most 2% of shown cases; if there is none, the highest threshold that still shows an answer. It is then frozen.

## 6. Order of use

Design and tuning on Millésime-Bench dev; the training checkpoint of the embedder on held-out training articles. Thresholds on calibration. The prompts and checks that make questions are developed on dev and frozen by a commit before the first calibration or test question is written. Then the confirmatory arms run once: retrieval arms on test and on FiscalQA-masked, systems on test. The two confirmatory sets can be read only through `open_test_set(reason)` and `open_masked_set(reason)`, which write time, commit, file hash and reason to `runs/test_access.log`. Generation and validation of the wording (section 2, steps 3 to 7) handle test questions before they are frozen; those runs are logged in the same file and print counts only. Rejected candidates and model replies of test, calibration and the masked set stay outside the repository until the confirmatory run is over, and are published afterwards. The README states how often each set was opened.

## 7. Run records

Each run stores commit, dataset hashes, model ids, prompt hash, seed, cost, latency and the result of every item. The numbers in the README are generated from these files.

## 8. What this evaluation cannot show

- Gold covers amounts with a unit. It says nothing about questions of interpretation, or about whether a text applies to a given taxpayer. In force and applicable are different things.
- Questions are written by a model from known gold. Real questions are messier.
- Questions that either of two models misreads, or for which either names a second article, are dropped. The set that remains is easier than a random one, and since Claude models write, check and answer it, it leans towards what Claude understands.
- A second wording is written against named rivals. This makes a question more specific and probably easier to retrieve, and a second try at a check that is not perfect lets a few more ambiguous questions through. Results are therefore shown for first and second wordings apart.
- The benchmark and the training questions of the embedder are both written by Claude models. Part of a gain in H3 may be adaptation to that style of question.
- A second valid article that both models miss in the rival check stays in the set and counts against the system that cites it.
- H4 is judged for the winner of H2, which is chosen on the same test cases. The figure for the winner is therefore slightly optimistic; both systems are reported.
- No lawyer has audited the questions. Until one does, no text of this project calls them human-audited.
- All model arms are Claude models; the second vendor is used only to check questions.

## 9. Deviations

Entries are dated. Nothing above this section is edited after commit `0a6a91d`.

**2026-12-27, clarifications, before any calibration or test question was written and before any system had run on dev.**

1. *Date expressions of implicit cases (section 2, categories).* The date of a case is fixed by the draw. For one fixed date the script now offers the writer several events ("à la date du décès", "à la date de la cession", ...) and, when the writer finds that none fits the subject, further kinds of expression for the same date. In the first try on dev with a single expression per case, 2 of 3 implicit cases were unusable. The kind that was used is stored with the case. Date, article and gold do not change.
2. *Metric of the pairwise arm comparisons (section 5).* The family with Holm's correction compares article recall at the k of H3 on the test split, with a two-sided exact sign test over articles. The section named the family and the correction but no metric.

**2026-12-27, freeze of the question material, before any calibration or test question was written.**

3. *Prompts and checks frozen (section 6).* The code and prompts that write and check questions are frozen as they stand in `src/millesime/bench`, git tree `082b107c0eba02606901712279d123afc485ea9a` (`git rev-parse <commit>:src/millesime/bench`). They produced the 100 dev cases. One run of the single pass on dev was read by the assistant that builds this project, 30 cases over all categories and every failure: no gold record was wrong. No lawyer took part.
4. *What the judge counts as said (section 3).* A condition or a basis of counting that stands in the quote of a claim counts as said, because the quote is shown with the answer. On dev the judge had given opposite verdicts on the two halves of one twin for this reason alone. A quote does not repair a subject or a condition that says something else.

**2026-12-27, clarification of the scorer, before any calibration answer and any test question existed.**

5. *Short supporting spans (section 3, grounded answer).* A gold span shorter than 20 characters must be quoted whole, apart from punctuation and spaces at its two ends. Found on dev: the span was "1.100 F." and a quote of the whole table line without its final full stop did not count. The amount must still be in the quote, longer spans still need an overlap of 20 characters, and the rule applies to every system.

**2026-12-27, amendments after an outside review of the design (a GPT model, read-only, no closed data), before any system had run on the test split or on FiscalQA-masked.** The wording check of the test questions was running at the time.

6. *Check of the judge (section 3).* The section promises 60 dev answers. What was labelled is 60 claims, because the judge gives its verdict on a claim; they come from fewer cases than 60, and the report gives the number. Two sets of labels exist, one by the assistant that builds this project, which is the same model as the judge, and one by a model of another vendor. 33 further claims were altered to be wrong. The three results are reported apart. Nearly every natural claim was right, so the check shows that the judge accepts right claims and catches constructed errors. How often it misses an error that a system makes by itself is not established.
7. *The larger model (section 4).* The section says that the final system also runs with `claude-sonnet-5-6` on the first 150 test cases. It is one run: the winner of H2, one sample, without the safety layer, because the gate is calibrated for the smaller model only. It shows what another model would change and is never described as the shipped configuration. The run differs from the winner's run in the model that plans, judges the evidence and answers, and in nothing else; the date reader stays on `claude-haiku-5-5`. The configurations of both systems are listed before the test set is opened, since the winner is not known then. Only the winner's is run, and the report refuses a second listed run.
8. *Reading of H2 (section 5).* The rule for H2 stays as it is. Its report also shows how many cases both systems, only one of them, or neither got right, and the power of the exact McNemar test for a true gain of one and of two points, at the share of differing cases in the first dev runs (4 of 100) and at the share seen on test. At 420 cases and 4% the power is 20% for one point and 59% for two, before the bootstrap has to pass as well. The test can therefore miss a small gain, and a verdict of `insufficient_evidence` does not mean that the two systems are equal.

**2026-12-27, a breach, before any system had run on the test split.**

9. *One test question partly seen (section 6).* While looking for the cause of a failed call in an error log, the assistant that builds this project saw the beginning of the wording of one test case, `test-comparison-0012`, without its answer. The systems, prompts and retrieval had been fixed before that (commit `db55fa1`) and are not changed for it. The case stays in the set, since no case is dropped, and the report names it.

**2026-12-27, clarifications after both gates were fitted and frozen (commit `040c70f`), before any system had run on the test split or on FiscalQA-masked.** They change no rule and no setting. They write down what the code already did.

10. *How the abstention model is chosen (section 5).* The section says that features and model are fitted on dev and FiscalQA original, and leaves out one rule of the code: when the model over all features does not beat a constant in the leave-one-article-out log loss, the best single feature is used alone. That happened for both systems. The single pass keeps the margin between the first two passages; on calibration it shows 73 of the 90 answerable cases with 1 error. The agent keeps the score of the first passage, with a weight of the wrong sign: a higher score counts as less safe. This comes from 13 errors and reads as noise. No threshold brings the agent to 2% errors on calibration, so the rule of section 5 gives the highest threshold that still shows an answer, which shows 1 case. The agent with the safety layer is therefore expected to withhold almost everything on the test split. The gates are not fitted again, because calibration has been seen.
11. *Cost limit of the larger model (section 4).* Item 7 says that the run with `claude-sonnet-5-6` differs from the winner's in the model and in nothing else. For the agent the limit on the cost of one question also differs, 0.50 USD in place of 0.02, because the same steps cost about twenty times more. The limit on the number of calls is the same.
12. *A run that stops (section 6).* A run that stops for a technical reason is resumed at the same commit; the stored replies are used again and no answered question is asked twice. If it can only go on after a change of the code, the change and its reason are added here before the run starts again.

**2026-12-27, an exploratory comparison, added after the test set was opened for the registered runs and before their results were read by the assistant that builds this project.** It decides none of the hypotheses, and no rule, setting or figure of H1 to H5 changes for it.

13. *Ordinary RAG over today's law.* The protocol compares retrievers with an index of current text, but no complete system. Two arms are added that search only the text in force on 2026-08-05, whatever date the question names, with the retriever, the number of passages and the model of our systems. `current_text` answers with a prompt that says nothing about dates, as an index of today's code would. `current_text_told` is told on which dates each passage applies and that all of them are today's text. Both run once on the test split at one listed configuration. Measure, fixed before the runs: per question with a gold amount, whether the answer states every gold amount (right), is shown without doing so (wrong), or is not shown (none). Version, date and quote are ignored, which favours the new arms. The difference to the winner of H2 is given with a two-sided 95% bootstrap interval over cases. The questions come from articles whose amount changed, so the result is not an error rate on everyday tax questions. The retrieval results of the test split had been seen by the session that coordinates this project when it asked for the comparison; the arms and the measure were written without reading any answer.
14. *Hard questions.* `data/challenge` holds 39 cases made after this protocol. The 30 evaluation cases run once for each system and are reported apart.

**2026-12-28, an interruption during the registered runs.** It changes no rule, setting or code.

15. *A pause (section 6, item 12).* The second pass of the agent on the test split (`agent`, sample 1, commit `4913efb`) was stopped by hand on 2026-12-28 at 01:19, about four minutes after its start, because the user asked for a pause of all work on the computer. No run record had been written, and nobody looked at its answers. It is resumed with the same configuration at the same commit; the stored replies are used again.
16. *A second pause.* The same run was resumed on 2026-12-28 at 02:23 at the same commit and stopped again by hand at 02:47, for the same reason. No run record had been written, and nobody looked at its answers. One planning call was on its way when the run was stopped; its reply is lost, so that call is sent again. Everything else in item 15 holds. The run went on from its stored replies on 2026-12-28 at 17:14, at the same commit.
17. *A third pause.* The registered runs were complete on 2026-12-28 at 18:19, and their results were read after that. The exploratory run of `current_text` on the test split (item 13, commit `d64e3ec`) had begun at 18:20 and was stopped by hand at 18:27, because the computer ran on battery. No run record had been written, and nobody looked at its answers. One call was on its way; its reply is lost, and it is sent again. The run went on from its stored replies on 2026-12-28 at 20:53, with the same configuration at the same commit. The arms, the measure and the report code for them were fixed before the registered results were read.

**2027-01-02, readings after every registered result was published.** They decide none of the hypotheses and change no rule, prompt, setting or stored answer.

18. *Recounts of stored runs on the opened test split.* The route of [decision record 8](adr/0008-single-search-first.md) and the check of `check_claim` are replayed from stored answers, without a model call. Each was replayed twice. The second replay of the route adds counts of the errors by kind and of the cases where only one side errs; the earlier figures do not change. The second replay of `check_claim` follows a stricter rule: the quote itself has to state the amount. The fault was found by a review with two articles outside the benchmark. The new rule was checked on the development split before the test split was read again. A reviewing session also read the committed gold of the test split once, in memory, for a recount; its entry in the log was written afterwards.
