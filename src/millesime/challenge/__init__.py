"""The legal challenge set: 40 harder cases on material that a program chooses.

Some of its articles gave training pairs to the fine-tuned embedder. The systems compared on
this set run on the base embedder, which never saw them: the set must not judge the fine-tuned
one.
"""

NOTE = (
    "Some articles of this set gave training pairs to the fine-tuned embedder. The systems "
    "compared on it run on the base embedder, which never saw them. It must not be used to "
    "judge the fine-tuned embedder. No lawyer reviewed it: the gold is a model's reading. A second "
    "review of the kept cases was also made by a model, not a person; what it rejected is listed "
    "in data/challenge/rejected.json."
)
