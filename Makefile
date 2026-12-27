-include Makefile.local

.PHONY: setup data up down ingest index eligibility splits api mcp demo-record lint types test test-db report check-report eval-gate ci

setup:
	uv sync

data:
	uv run python -m millesime.data.fetch

up:
	docker compose up -d --wait db

ingest:
	uv run python -m millesime.store.ingest

# Needs `make ingest`; downloads the two embedding models into .local/ and embeds for a while.
index:
	uv run python -m millesime.index.build
	uv run python -m millesime.index.embed

eligibility:
	uv run python -m millesime.bench.eligibility

# COMMIT is the commit that added the protocol and the quotas.
splits:
	uv run python -m millesime.bench.splits --protocol-commit $(COMMIT)

# Port 8100. Recorded mode by default; `MILLESIME_API_MODE=live make api` calls models.
api:
	uv run python -m millesime.api

# Over stdio. `make api` serves the same tools over streamable HTTP at /mcp.
mcp:
	uv run python -m millesime.mcp

# Paid calls. `make demo-record ARGS=--dry-run` projects the cost and sends nothing.
demo-record:
	uv run python -m millesime.demo.record $(ARGS)

# Results, figures and the generated blocks of README.md and docs/EVALUATION.md, from the runs
# named in reports/confirmatory.json. No key, no model, no database.
report:
	uv run python -m millesime.report build

check-report:
	uv run python -m millesime.report check

# Scores the stored answers of every run again with today's scorer.
eval-gate:
	uv run python -m millesime.report gate

# Never pass -v here: the database volume survives `down`.
down:
	docker compose --profile observability down

lint:
	uv run ruff check .
	uv run ruff format --check .

types:
	uv run pyright

test:
	uv run pytest -m "not db"

test-db:
	uv run pytest -m db

# Sequential sub-makes keep the order under -j. In CI a missing corpus or database must
# fail the run, never skip it.
ci:
	$(MAKE) lint
	$(MAKE) types
	$(MAKE) data
	$(MAKE) up
	MILLESIME_REQUIRE_ALL=1 $(MAKE) test
	MILLESIME_REQUIRE_ALL=1 $(MAKE) test-db
	$(MAKE) check-report
	$(MAKE) eval-gate
