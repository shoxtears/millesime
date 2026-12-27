"""Serve on port 8100: `python -m millesime.api`; `MILLESIME_API_MODE=live` to call models."""

from pathlib import Path

import uvicorn
from fastapi import FastAPI

from millesime.api.app import create_app
from millesime.api.backend import Backend
from millesime.api.recorded import RecordedBackend
from millesime.api.settings import PORT, ApiSettings
from millesime.api.shipped import Shipped, load_shipped
from millesime.config import Settings
from millesime.demo.recordings import load_recordings


def _not_evaluated(shipped: Shipped, reports: Path) -> str:
    """Why what would be served live is not what was evaluated; empty when it is."""
    if not shipped.decided:
        return f"{reports}/shipped.json does not exist: nothing is decided"
    return f"what would be served {shipped.differs}" if shipped.differs else ""


def build_app(settings: Settings, api: ApiSettings) -> FastAPI:
    shipped = load_shipped(api.reports)
    backend: Backend
    if api.mode == "live":
        if not api.experimental and (problem := _not_evaluated(shipped, api.reports)):
            raise ValueError(f"{problem}. Set MILLESIME_API_EXPERIMENTAL=1 to serve live anyway.")
        from millesime.api.live import live_backend

        backend = live_backend(settings, api, shipped)
    else:
        backend = RecordedBackend(settings.database_url, load_recordings(api.recordings), shipped)
    return create_app(
        backend, database_url=settings.database_url, corpus_date=settings.today, settings=api
    )


def main() -> None:
    api = ApiSettings.load()
    uvicorn.run(build_app(Settings.load(), api), host=api.host, port=PORT)


if __name__ == "__main__":
    main()
