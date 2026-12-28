# bge-m3-fiscal

A copy of [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) (revision `5617a9f6`, MIT licence),
fine-tuned to find the article of French tax law that answers a question. It turns a question or a
passage into one vector of 1,024 numbers. The weights are not published; the commands below make
them again.

## Use

The dense half of the search in Millésime, over passages of the Code général des impôts, its
annexes and the Livre des procédures fiscales. It does not know dates: the database filters the
versions in force before the vectors are compared. Other codes, other languages and general search
were not tested.

## Training data

- 2,959 questions, each written by Claude Haiku from one passage. 2,571 are used for training
  (2,036 articles) and 388 are held out (388 other articles).
- Only articles of the training split. No article of the development, calibration or test
  questions, or of FiscalQA, appears, neither as an answer nor as a wrong example. Passages that
  nearly repeat such an article were removed too.
- Four styles in about equal parts: a practitioner's question, keywords, everyday words, a
  concrete situation. A program dropped 250 of 3,200 questions, most because they copied the text.
- Each question comes with up to two wrong passages: one that BM25 ranks high and one from the
  same chapter.
- Law texts: Légifrance (Licence Ouverte 2.0), through fiscal-fr-bench (CC BY 4.0).

No person read more than a sample of 30 questions.

## Training

Two epochs of 41 steps, batches of 64 questions, learning rate 2e-5 with 10% warm-up,
`CachedMultipleNegativesRankingLoss`, passages up to 512 tokens. Only the top 6 of 24 encoder layers
are trained: the whole model does not fit in the 16 GB of the Mac it ran on. It took about two
hours. No two passages of a batch come from the same article, because another version of the right
article is not a wrong answer.

The epoch with the best recall on the held-out articles is kept.

| | Article recall@5, 388 held-out questions |
|---|---|
| bge-m3 as published | 89.2% |
| after epoch 1 (kept) | 94.6% |
| after epoch 2 | 94.3% |

These questions were written by the same model and prompt as the training questions, so this
figure says that the training worked and little about real questions.

## Results

On the two open sets the tuned model does not find more. Mean over articles of the recall of each
article; bounds are one-sided 95%, from a bootstrap over articles (`reports/finetune_dev.json`):

| Set | Arm | k | bge-m3 | tuned | Difference | Bounds |
|---|---|---|---|---|---|---|
| dev, 84 questions | dense | 1 | 80.0% | 79.2% | -0.8 | [-6.7, +5.0] |
| | dense | 5 | 96.7% | 96.7% | 0.0 | [-3.3, +3.3] |
| | hybrid | 1 | 90.0% | 90.0% | 0.0 | [-3.3, +3.3] |
| | hybrid, reranked | 1 | 100% | 100% | 0.0 | |
| FiscalQA, 209 questions | dense | 1 | 84.5% | 91.1% | +6.6 | [-0.6, +14.9] |
| | dense | 5 | 100% | 97.0% | -3.0 | [-9.1, 0.0] |
| | hybrid | 1 | 87.8% | 90.5% | +2.7 | [-0.7, +8.7] |
| | hybrid, reranked | 1 | 95.2% | 95.2% | 0.0 | |

What got worse: on dev five questions lose the first place and three gain it. The five that lose are
four twins, where the same question is asked on two dates, and one with an implied date. After the
reranker nothing is left of either effect.

The closed sets were opened once, after that. The question fixed in advance (H3 of the
[protocol](PREREGISTRATION.md)) was whether the tuned model finds the right article first more
often in the dense arm on the test split:

| Set | Arm | Right article first, tuned less public | Bounds |
|---|---|---|---|
| test, 417 questions, 297 articles | dense (86.5% against 85.5%) | +1.0 points | lower -1.7 |
| | hybrid | +0.3 | [-1.3, +2.0] |
| | hybrid, reranked | 0.0 | [0.0, 0.0] |
| FiscalQA without article numbers, 184 questions, 30 articles | dense | +10.0 | [+3.3, +18.3] |

**Verdict: insufficient evidence.** No gain is shown, and the data do not rule a small one out. The
gain on FiscalQA was a secondary figure without a verdict; it rests on 30 articles, and on the same
questions the tuned model has the right article among the first five less often (173 of 184
questions against 183).

**Millésime does not use this model.** Once the reranker has ordered the passages, both models give
the same result, and the public one needs no upkeep.

## Limits

- The questions are synthetic. People write shorter and vaguer ones.
- Only one training run with one seed was made, so the spread between runs is unknown.
- Two settings, the frozen layers and the batch size, were chosen for memory, not for quality.

## Make it again

```
uv run python -m training.build_data --limit-usd 1.5
uv run python -m training.train --base BAAI/bge-m3 --name bge-m3-fiscal
uv run python -m millesime.index.embed .local/models/bge-m3-fiscal
```

The first command needs an API key and cost 0.20 USD.
