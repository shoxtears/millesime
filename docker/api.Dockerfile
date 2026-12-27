# The API of the demo, in recorded mode: no torch, no sentence-transformers, no model SDK.
FROM python:3.13-slim@sha256:8ecf205d1da0963036b80808e1d91b2a92c6eb305ecf9e663b5b4934e33d0f1f AS build
COPY --from=ghcr.io/astral-sh/uv:0.11.8@sha256:3b7b60a81d3c57ef471703e5c83fd4aaa33abcd403596fb22ab07db85ae91347 /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
# The locked versions of everything recorded mode needs.
RUN uv export --frozen --no-dev --no-emit-project \
      --prune torch --prune sentence-transformers --prune transformers --prune anthropic \
      > requirements.txt \
 && uv venv /opt/venv \
 && uv pip install --python /opt/venv --require-hashes --no-cache -r requirements.txt

FROM python:3.13-slim@sha256:8ecf205d1da0963036b80808e1d91b2a92c6eb305ecf9e663b5b4934e33d0f1f
COPY --from=build /opt/venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH PYTHONPATH=/app/src PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.local/hf HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
WORKDIR /app
RUN useradd --uid 10001 --no-create-home app \
 && mkdir -p data/raw .local reports \
 && chown app data/raw .local reports
# The sources keep their layout: migrations and settings are found relative to them.
COPY pyproject.toml ./
COPY migrations migrations
COPY src src
COPY demo demo
COPY --chown=app reports reports
COPY docker/prepare.py docker/prepare.py
USER app
EXPOSE 8100
CMD ["sh", "-c", "python docker/prepare.py && exec python -m millesime.api"]
