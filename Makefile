-include Makefile.local

.PHONY: setup data up down ingest index eligibility splits api mcp demo-record demo demo-down demo-gif web web-types lint types test test-db trace report check-report eval-gate ci static-demo static-serve static-test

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

# Port 8100. Recorded mode by default; `MILLESIME_API_MODE=live make api` calls models, and until
# reports/shipped.json exists also needs MILLESIME_API_EXPERIMENTAL=1.
api:
	uv run python -m millesime.api

# Over stdio. `make api` serves the same tools over streamable HTTP at /mcp.
mcp:
	uv run python -m millesime.mcp

# Paid calls. `make demo-record ARGS=--dry-run` projects the cost and sends nothing.
demo-record:
	uv run python -m millesime.demo.record $(ARGS)

# The page on port 3100, against `make api`.
web:
	cd web && pnpm install --frozen-lockfile && NEXT_TELEMETRY_DISABLED=1 pnpm run dev

# The page's types, from the OpenAPI schema of the API.
web-types:
	uv run python web/scripts/openapi.py web/openapi.json
	cd web && pnpm run types

# Needs Docker only: database, API in recorded mode and page, with volumes of their own.
DEMO_PROJECT ?= millesime-demo
demo:
	@sh docker/check-ports.sh $(DEMO_PROJECT)
	docker compose -p $(DEMO_PROJECT) --profile demo up --build --wait web
	@echo "Millesime demo: http://localhost:$${MILLESIME_WEB_PORT:-3100}"
	@echo "Stop it with: make demo-down"

# Removes the demo's containers; its volumes stay.
demo-down:
	docker compose -p $(DEMO_PROJECT) --profile demo down

# The page without API or database, in web/out. Needs the database of `make up ingest`.
# BASE_PATH is where it will be served, such as /millesime.
BASE_PATH ?=
static-demo:
	uv run python web/scripts/snapshot.py web/snapshot
	cd web && pnpm install --frozen-lockfile
	cd web && NEXT_TELEMETRY_DISABLED=1 BASE_PATH=$(BASE_PATH) pnpm run build:static
	cp -R web/snapshot web/out/snapshot
	touch web/out/.nojekyll
	python3 web/scripts/size.py web/out

# Port 3100. Give the BASE_PATH of the build.
static-serve:
	python3 web/scripts/serve.py web/out $(BASE_PATH)

# Browser tests of the copy as GitHub Pages would serve it.
static-test:
	$(MAKE) static-demo BASE_PATH=/millesime
	cd web && pnpm exec playwright install chromium && pnpm run test:static

# Records the 60-second path to docs/media/demo.gif. Needs pnpm, ffmpeg, the database of
# `make up ingest index` and the ports 3100 and 8100 free.
demo-gif:
	cd web && pnpm install --frozen-lockfile && pnpm exec playwright install chromium
	cd web && NEXT_TELEMETRY_DISABLED=1 pnpm run gif

# Results, figures and the generated blocks of README.md and docs/EVALUATION.md, from the runs
# named in reports/confirmatory.json. No key, no model, no database.
report:
	uv run python -m millesime.report build

check-report:
	uv run python -m millesime.report check

# Scores the stored answers of every run again with today's scorer.
eval-gate:
	uv run python -m millesime.report gate

# Spans of one recorded demo question, shown at http://localhost:6106: stored replies, so no key,
# no model call and no cost. Needs `make up ingest index` and the replies that `make demo-record`
# stored here. Stop Phoenix with `docker compose stop phoenix`.
# Phoenix runs without a password: for a local machine only.
trace:
	docker compose --profile observability up -d --wait phoenix
	MILLESIME_OTLP_ENDPOINT=http://127.0.0.1:6106 HF_HUB_OFFLINE=1 uv run python -m millesime.tracing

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
