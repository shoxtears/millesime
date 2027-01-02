# Case study: answering from the law of the right year

## Problem

Until the end of 2027 the tax office can still correct the VAT of 2024: it usually has three years
(article L176 of the Livre des procédures fiscales). Take a shop that sold goods for 88 000 € in
2023 and charged no VAT in 2024. The law of 2024 exempted a small seller up to 91 900 € of sales in
the year before (article 293 B of the tax code). The text of August 2026, the date of this
collection, says 85 000 €, and by that the shop looks wrong. Since 1 January 2027 the VAT rules
stand in another code, which the collection does not hold.

An ordinary AI search holds only today's text (here and below, that of 5 August 2026). It often
finds nothing. When it does answer, it can quote a real article and give the wrong amount. The quote
is real, so the mistake is hard to see.

The recorded example is another one, chosen because it shows the problem clearly: above how much
other income can a farmer no longer deduct a farm loss? The text in force said 350 000 F at the end
of 2000, 101 300 € at the start of 2009 and 125 419 € in August 2024. The ordinary search answered
127 677 €, today's amount, all three times. Millésime gave the three right ones, each with its quote.

Which day to ask about is the adviser's part. Amounts indexed every year, like this one, enter the
Code months after the finance law that sets them, so the amount for the income of a year can stand
in a version of the next year. Millésime answers for the text in force on a day and does not make
that link. A question about "income of 2023" is read as 31 December 2023, which for such an amount
gives the one of the year before.

## Who has it

Tax advisers and accountants who defend past declarations, tax teams during an audit, and legal
publishers who add a question box to a collection of versions. The same problem exists wherever
a rule depends on a date: insurance terms, collective agreements, drug labels, internal policies.

## Result

The same 417 questions about amounts on past dates went to ordinary search over today's law and to
Millésime. Same model, same search engine.

| | Right amount | Wrong amount shown | No answer |
|---|---|---|---|
| Ordinary search | 54 (13%) | 102 (24%) | 261 (63%) |
| Ordinary search, told its text is today's | 30 (7%) | 20 (5%) | 367 (88%) |
| Single search of the law on that date | 394 (94%) | 6 (1%) | 17 (4%) |
| Millésime | 400 (96%) | 3 (1%) | 14 (3%) |

On this test most of the gain comes from storing and searching the law by date. The agent adds 6
right answers to a single dated search.

When ordinary search shows an amount, two times out of three it is wrong. Telling it the dates makes
it careful and nearly silent. Millésime gives the right amount 83 points more often than the first
(95% interval 79 to 86) and 89 points more often than the second (86 to 92).

The questions were chosen from articles whose amount changed, so this is not the error rate on
everyday tax questions. The comparison was added after the test set was opened, and the report
calls it exploratory. No lawyer reviewed the questions.

I then added 30 hard questions: exceptions, transitional rules, amounts set in a second article,
false premises. Of the 27 that have an amount to give, Millésime gets 24 right, shows 2 wrong ones
and gives no answer once. A single dated search gets 20 right. Ordinary search gets 16 right and shows
1 wrong one, because many of these amounts have not changed since. The three misses of Millésime are
all transitional rules, which keep the old amount for cases that began before a certain date. Once
the model had the paragraph and quoted the general rule, once the paragraph was not among the
passages, and once the article was not found. I saw this after the runs and changed nothing. Thirty questions, read by a model and not
by a lawyer, show where it breaks and not how often.

## What was built

- **A database that knows time.** The published periods of 278 articles overlap. Loading settles
  this once, and PostgreSQL then refuses two versions of an article for the same day.
- **Search inside one date.** The date is read from the question; if there is none, the system
  asks. Only versions in force on that day are searched, by words and by meaning, and a second
  model orders what was found.
- **A check without a model.** A program compares version, date, quote and amount with the
  database. An answer that fails gets one repair; if it still fails, it is withheld.
- **A safety layer, now off.** A small statistical model that withholds answers that look risky. It
  missed its bar; see below.

It runs behind an API and a web page. An MCP server offers the search in the law of a date, without
the answers. Its tool `check_claim` takes an article, a date, a quote and an amount from another
assistant. The claim stands only if the quote is in the law of that day and itself states the amount.
It cannot say whether the amount answers the question. The
[evaluation](EVALUATION.md#checking-the-claim-of-another-assistant) counts what it caught and where
it raised a false alarm.

## Decisions that the measurements made

For the agent, the search model and the safety layer, the rules and the bar were committed before the
questions of this benchmark were written.

**The agent stays.** It plans its searches, judges what it found and searches again if needed. On
416 test cases it was fully right on 394; one well built search followed by one answer was right
on 380. It costs 1.86 times as much per test case and was allowed up to four times. It is also
slower: 19 seconds at the median for a question against 8, on a laptop.

**A cheaper route was tried and is not served yet.** It sends every question through the single
search and calls the agent only when that refuses or fails the check. Replayed on the stored test
runs, it was faster and cheaper than the agent and gave slightly more right amounts. It also showed
more cases with an error, mostly wrong conditions behind true quotes, which the program check cannot
see. The difference could be chance. But the agent had won a registered test, while the route was
tried on a set that was already open and failed one of its own conditions. So the agent stays until
new questions decide. The figures are in [decision record 8](adr/0008-single-search-first.md).

**The fine-tuned search model goes.** Trained on 2,571 questions written from the law, it found the
right article first one point more often, which the data cannot tell from chance. With the reranker
behind it the difference is zero. The public model stays.

**The safety layer goes.** With it the agent answered 5 of the 297 questions it could have
answered. It had 13 errors to learn from, too few: of five signals only one was kept, and it pointed
the wrong way. Without the layer 9 of the agent's 288 answers had an error. In 6 of them the
article did not support a claim, in 4 a condition was wrong, in 2 an amount and in 1 the version or
the quote; one answer may have several. The check by program cannot see the first two kinds.

A larger model in place of the small one was planned and has not been run.

## What production would need

1. A daily feed from Légifrance in place of the frozen collection, with an alert when a new
   version overlaps an old one.
2. The editor's note of an article (NOTA) shown to the model as well. It often says from when a
   version applies, so it is the next thing to try for transitional rules. It has not been tested.
3. Administrative doctrine beside the code, since advisers rely on both.
4. A sample of answers reviewed by tax lawyers each month.
5. Monitoring of refusals, and a new calibration of the safety layer after any change of model,
   prompt or index.
6. Access control and a record of who asked what. Client facts appear in questions.

First deployment, as I would do it: one team, one tax, the articles they cite most, answers shown
beside the text of the version, and a button that says "wrong". Four weeks of that say more than
the benchmark.
