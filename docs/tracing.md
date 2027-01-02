# Tracing one question

The server can send OpenTelemetry spans for every step of a question: the date, the plan, each
database search, the reranker, the model calls and the program check, with time, tokens, cost and
model. It is off unless `MILLESIME_OTLP_ENDPOINT` names a collector.

```bash
make trace
```

This starts Phoenix at http://localhost:6106 and traces one question of the demo. The search and the
reranker run for real. The model replies are stored ones, replayed at their recorded speed, so no key
is needed and nothing is paid. It needs a built index (`make index`) and the stored replies of
`make demo-record`, which are not in the repository. `docker compose stop phoenix` stops it.

![One traced question in Phoenix: three searches, each followed by the reranker, take most of the 18 seconds](media/trace.png)

- **No text in the spans.** The question, the queries, the passages, the replies, the dates and the
  messages of errors are left out. One function writes attributes, and only names on a list pass.
- **Phoenix runs here without a password, for a local machine only.** Its port is bound to 127.0.0.1,
  and any program on the machine can read and change the traces. Set `PHOENIX_ENABLE_AUTH` to
  `"true"` in `compose.yaml` before opening the port to anyone else.
- **Not traced on their own:** looking an article up by its number, and turning the question into a
  vector. Their time is inside the `search` step.
