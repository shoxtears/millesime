"""Turn retrieved passages into an answer, and check that answer against the corpus.

Nothing is re-exported: importing `verifier` must not load the LLM client that `answerer` uses.
"""
