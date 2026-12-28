# Millésime-Bench

Questions about French tax law whose answer depends on a date. Each case has gold computed by a
program: the date, the version of the article in force on it, the amount with its unit, and the
passage that states it. The sizes reached, the faults found by each check and the results are in
the [evaluation report](EVALUATION.md); the rules, fixed before the draw, are in the
[protocol](PREREGISTRATION.md).

| File | Use |
|---|---|
| `data/bench/dev.jsonl` | design, prompts, choice of retriever |
| `data/bench/calibration.jsonl` | thresholds of the abstention gates, nothing else |
| `data/bench/test.jsonl` | the confirmatory runs, once for each listed configuration |
| `data/challenge/{dev,eval}.jsonl` | hard cases, a separate later result |

## What a case looks like

Six categories: the same question on two dates (counted once, right only if both answers are
right), a date given through an event or a small calculation, a comparison of two dates, a refusal
because the article did not exist yet or no longer, a refusal because the question lies outside the
corpus, and a question without the date it needs, where the right move is to ask.

Cases and questions are therefore two counts. The test split has 416 cases and 536 questions: 120
cases ask the same question on two dates (240 questions), the other 296 ask one each. Of the 536
questions 417 have an amount to give; 79 should be refused and 40 should be answered by asking for
the date. The score of the protocol counts cases, the comparison with ordinary search counts
questions with an amount, and every interval is drawn over cases or articles.

A record holds `case_id`, `category` and `questions`; a question holds its `prompt`, the expected
`action` (`answer`, `refuse`, `ask`) and `propositions` with `on`, `cid`, `version_id`, `value`,
`unit`, `subject`, `condition`, `span` and the position of the span in the article.

## Where it comes from

The law texts are those of [fiscal-fr-bench](https://github.com/rosecymbler/fiscal-fr-bench)
(commit `6ca3807d`), which extracts them from Légifrance: the Code général des impôts with its
four annexes and the Livre des procédures fiscales, 32,436 versions of 8,076 articles.

1. A program finds articles in which an amount was replaced between two versions while the words
   around it stayed, and drops every ambiguous one (497 articles are left).
2. A seeded draw fixes article, category and dates.
3. Claude Sonnet writes the question from the gold record. It cannot change the gold.
4. A program checks the wording: no article number, no gold amount, the date present.
5. Claude Sonnet and GPT each answer from the gold text alone, and each picks the passages that
   answer the question out of six. A case stays only if both find the gold amount and only the
   gold passage. A case that fails gets one second wording.

## Who checked it

Models and programs. No lawyer and no other person has reviewed the questions or the gold. The
assistant that built the project read 30 cases of the development split next to their gold and
found no wrong gold. That checks the method. The test cases were not read, apart from the beginning
of one question that was seen by accident (section 9, item 9, of the protocol).

## The challenge set

The main benchmark is clean by design. `data/challenge/` holds 39 cases (9 for development, 30
for one evaluation) where the easy reading is wrong. It was made after the protocol, so it tests
none of its hypotheses and is reported apart.

| Kind | Cases | The trap |
|---|---|---|
| Transitional rule | 7 | the article itself says from when or for whom an amount applies, and that differs from the date of the version |
| Two articles | 10 | the article in question names another one, which holds the amount |
| Exception | 16 | the general rule is easy to quote, and the case falls under its exception |
| False premise | 6 | the question states an amount of another version, or relies on an article that had ended |

A program chose the articles and the dates: in all 39 cases the gold date is the one it drew.
Claude Opus wrote question and gold from the text, and
a program checked every quote, amount and date. Claude and GPT then answered without the gold, and
a case stayed only if both agreed and a reading that takes the shortcut came out elsewhere. Claude
Opus read the gold of the 54 cases left against the full texts and rejected 7; the reasons are in
`data/challenge/rejected.json`. No person has reviewed the set.

It is small, so one case moves a kind by many points. Cases on which the two readers disagree are
missing, and these may be the hardest. In 5 of the 10 cases on two articles a plain search in the
second article is enough: 3 of the 8 in the evaluation split and both of the 2 for development.
Two evaluation cases are kept with a known doubt, because a NOTA of the article bears on how it
applies: `challenge_eval-two_articles-0003` (article 242 nonies B of annex II) and
`challenge_eval-exception-0004` (article 1840 Y). Some articles also served to train the
fine-tuned embedder, so the set must not be used to judge that model.

## Known gaps

- Only amounts, rates and periods. Questions about definitions, scope or procedure are missing.
- Only changes that a program can isolate. Articles with entangled conditions are filtered out,
  so the questions are likely easier than those of a practitioner.
- One article answers each question. Law that has to be read across articles is tested only by the
  few cases of the challenge set.
- The wording is a model's: precise, long and close to the vocabulary of the text. People ask
  shorter and vaguer questions.
- Questions kept are those two models could answer from the right passage. Cases both models
  misread are missing, which favours systems built on such models.
- Many changes are the restatement of francs in euros; the kind of change is stored with the
  case and reported apart.
- Consolidated texts can carry the date of a consolidation instead of the date a rule took
  effect. Gold follows the dates of the corpus.

## Use

The files carry a canary string so that they can be found in training data. Please keep it, and
do not train on them.

Not legal advice, and not a measure of whether a system is fit to give it.

## Licence

The corpus is published under CC BY 4.0 by its authors, from Légifrance and Judilibre data under
the Licence Ouverte 2.0 (Etalab). The question sets in `data/bench` and
`data/challenge` quote it and are published
under CC BY 4.0 with the same attribution. The code of this repository is under the MIT licence.
