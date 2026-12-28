"""Serve on port 8100: `python -m millesime.api`; `MILLESIME_API_MODE=live` to call models."""

import uvicorn
from fastapi import FastAPI

from millesime.api.app import create_app
from millesime.api.backend import Backend
from millesime.api.recorded import RecordedBackend
from millesime.api.settings import PORT, ApiSettings
from millesime.api.shipped import load_shipped, not_evaluated
from millesime.config import Settings
from millesime.demo.recordings import load_recordings


def build_app(settings: Settings, api: ApiSettings) -> FastAPI:
    shipped = load_shipped(api.reports)
    backend: Backend
    if api.mode == "live":
        if not api.experimental and (problem := not_evaluated(shipped, api.reports)):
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
