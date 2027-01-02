"""The routes. `create_app` takes the backend, so that tests give it a scripted one."""

import asyncio
import logging
import threading
from collections.abc import AsyncGenerator, AsyncIterable, Iterator
from contextlib import asynccontextmanager, suppress
from datetime import date
from typing import Annotated, Any

import psycopg
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from fastapi.sse import EventSourceResponse, ServerSentEvent
from starlette.types import ASGIApp, Receive, Scope, Send

from millesime.agent.outcome import Step
from millesime.api.backend import Backend
from millesime.api.budget import Cancelled, DailyLimit
from millesime.api.diff import diff_words
from millesime.api.law import (
    Article,
    NoArticle,
    Timeline,
    article_at,
    horizon_notice,
    timeline,
)
from millesime.api.models import (
    Answered,
    ArticleError,
    AskRequest,
    Diff,
    ErrorEvent,
    Health,
    Prepared,
    PreparedDate,
    Questions,
    Run,
    StepEvent,
)
from millesime.api.settings import ORIGINS, ApiSettings, Mode
from millesime.api.shipped import Shipped
from millesime.demo.questions import expand, load_questions
from millesime.demo.recordings import load_recordings
from millesime.llm import BudgetExceeded, TransportError
from millesime.mcp.server import build_server
from millesime.store.query import Store

_log = logging.getLogger("millesime.api")

_BUSY = "The server is answering as many questions as it can. Try again in a moment."
_CROSS_SITE = "Requests from other web sites are refused."
# The names the server is asked under: "api" is the page's container in compose.yaml. Any other
# is refused, or a site that points its own name at 127.0.0.1 could read the replies.
_HOSTS = ["localhost", "127.0.0.1", "api"]
# How often a waiting request looks whether its client is still there.
_POLL_SECONDS = 0.1
_NOT_FOUND: dict[int | str, dict[str, Any]] = {404: {"model": ArticleError}}
_NO_DATABASE = "The database is not answering, so the law cannot be read. Try again in a moment."
# The shortest wait for a connection that libpq takes.
_HEALTH_SECONDS = 2


class _SameSiteOnly:
    """A browser marks the requests another site makes it send. None of them is served: a
    question costs money, and nothing here is meant for another site."""

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and (b"sec-fetch-site", b"cross-site") in scope["headers"]:
            refusal = JSONResponse({"message": _CROSS_SITE}, status_code=403)
            await refusal(scope, receive, send)
            return
        await self._app(scope, receive, send)


def create_app(
    backend: Backend, *, database_url: str, corpus_date: date, settings: ApiSettings
) -> FastAPI:
    mcp = build_server(database_url, corpus_date)
    # Stateless: each call stands alone, so there is no session to keep or to expire.
    mcp_app = mcp.streamable_http_app(
        streamable_http_path="/mcp", stateless_http=True, json_response=True
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncGenerator[None]:
        async with mcp.session_manager.run():
            yield

    app = FastAPI(
        title="Millésime",
        description="French tax law as in force on a date.",
        lifespan=lifespan,
    )
    # Its routes rather than a mount, which would answer on `/mcp/` only.
    app.router.routes.extend(mcp_app.routes)
    app.add_middleware(_SameSiteOnly)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(ORIGINS),
        allow_methods=["GET", "POST"],
        allow_headers=["content-type"],
    )
    # Added last, so that it looks first.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=_HOSTS)
    slots = threading.BoundedSemaphore(settings.max_runs)

    def checked_question(question: str) -> str:
        if len(question) > settings.max_question_chars:
            limit = settings.max_question_chars
            raise HTTPException(422, f"a question holds at most {limit} characters")
        return question

    # A dependency: a stream has sent its status before its first line runs.
    def checked_request(body: AskRequest) -> AskRequest:
        checked_question(body.question)
        if body.today and body.today > corpus_date:
            raise HTTPException(422, f"the corpus ends on {corpus_date}: today cannot be later")
        return body

    def store() -> Iterator[Store]:
        with psycopg.connect(database_url, autocommit=True) as connection:
            yield Store(connection)

    @app.exception_handler(NoArticle)
    def no_article(_: object, error: NoArticle) -> JSONResponse:
        body = ArticleError(reason=error.reason, message=error.message)
        return JSONResponse(body.model_dump(), status_code=404)

    @app.post(
        "/ask",
        response_class=EventSourceResponse,
        responses={
            200: {
                "model": StepEvent | Answered | ErrorEvent,
                "description": "Events `step`, then `answer`, or `error`.",
            }
        },
    )
    async def ask(
        body: Annotated[AskRequest, Depends(checked_request)],
    ) -> AsyncIterable[ServerSentEvent]:
        if not slots.acquire(blocking=False):
            yield _event("error", ErrorEvent(message=_BUSY))
            return
        loop = asyncio.get_running_loop()
        events: asyncio.Queue[ServerSentEvent | None] = asyncio.Queue()
        cancelled = threading.Event()

        def send(event: ServerSentEvent | None) -> None:
            # The loop is gone when the server stops during a run.
            with suppress(RuntimeError):
                loop.call_soon_threadsafe(events.put_nowait, event)

        def on_step(step: Step, run: Run) -> None:
            cost = step.cost_nanousd / 1e9
            view = StepEvent(
                node=step.node,
                summary=step.summary,
                cost_usd=cost,
                latency_ms=step.latency_ms,
                wall_ms=step.wall_ms,
                replayed_calls=step.replayed_calls,
                run=run,
            )
            send(_event("step", view))

        def work() -> None:
            # The slot is held until the run has stopped, not until the client has left.
            try:
                today = body.today or corpus_date
                answered = backend.answer(
                    body.question, today, on_step=on_step, cancelled=cancelled
                )
                send(_event("answer", answered))
            except Cancelled:
                pass
            except Exception as error:
                send(_event("error", ErrorEvent(message=_plain(error))))
            finally:
                slots.release()
                send(None)

        try:
            threading.Thread(target=work, name="millesime-run", daemon=True).start()
        except BaseException:
            slots.release()
            raise
        try:
            while (event := await events.get()) is not None:
                yield event
        finally:
            cancelled.set()

    # A POST with a JSON body, which another site cannot send without asking first.
    @app.post("/static-answer")
    async def static_answer(
        body: Annotated[AskRequest, Depends(checked_request)], request: Request
    ) -> Answered:
        if not slots.acquire(blocking=False):
            raise HTTPException(429, _BUSY)
        cancelled = threading.Event()

        def work() -> Answered:
            try:
                today = body.today or corpus_date
                return backend.current_text(body.question, today, cancelled=cancelled)
            finally:
                slots.release()

        run = asyncio.get_running_loop().run_in_executor(None, work)
        try:
            while not run.done():
                if await request.is_disconnected():
                    cancelled.set()
                await asyncio.wait({run}, timeout=_POLL_SECONDS)
            return await run
        except Cancelled:
            raise HTTPException(499, "the client left") from None
        except Exception as error:
            raise HTTPException(503, _plain(error)) from None
        finally:
            cancelled.set()

    @app.get("/articles/{cid}", responses=_NOT_FOUND)
    def article(cid: str, law: Annotated[Store, Depends(store)], as_of: date) -> Article:
        return article_at(law, cid, as_of, corpus_date)

    @app.get("/articles/{cid}/timeline", responses=_NOT_FOUND)
    def article_timeline(cid: str, law: Annotated[Store, Depends(store)]) -> Timeline:
        return timeline(law, cid, corpus_date)

    @app.get("/articles/{cid}/diff", responses=_NOT_FOUND)
    def article_diff(
        cid: str,
        law: Annotated[Store, Depends(store)],
        first: Annotated[date, Query(alias="from")],
        second: Annotated[date, Query(alias="to")],
    ) -> Diff:
        old = article_at(law, cid, first, corpus_date)
        new = article_at(law, cid, second, corpus_date)
        notice = horizon_notice((first, second), corpus_date)
        return Diff(
            cid=cid,
            num=new.num,
            old_version_id=old.version_id,
            new_version_id=new.version_id,
            segments=tuple(diff_words(old.text, new.text)),
            beyond_corpus=bool(notice),
            notice=notice,
        )

    @app.get("/questions")
    def questions(law: Annotated[Store, Depends(store)]) -> Questions:
        if not settings.questions.is_file():
            return Questions(questions=())
        recordings = load_recordings(settings.recordings)
        replayable = recordings.configuration == backend.shipped.digest
        prepared: list[Prepared] = []
        for item in load_questions(settings.questions):
            dates = tuple(
                PreparedDate(
                    date=asked.on,
                    text=asked.question,
                    recorded=replayable
                    and recordings.find(asked.question, corpus_date) is not None,
                )
                for asked in expand([item], law, corpus_date)
            )
            prepared.append(
                Prepared(
                    id=item.id,
                    text=item.question,
                    english=item.english,
                    note=item.note,
                    dates=dates,
                )
            )
        return Questions(questions=tuple(prepared))

    # Unset fields are left out: the static copy saves this reply as it is.
    @app.get("/health", response_model_exclude_unset=True, responses={503: {"model": Health}})
    def health(response: Response) -> Health:
        shipped = backend.shipped
        gate = shipped.gate
        up = _database_answers(database_url)
        state: dict[str, Any] = {} if up else {"message": _NO_DATABASE}
        if backend.mode == "live":
            state["searches"] = up
        if not up:
            response.status_code = 503
        return Health(
            **state,
            status="ok" if up else "unavailable",
            mode=backend.mode,
            corpus_date=corpus_date,
            system=shipped.choice.system,
            retriever=shipped.choice.retriever,
            shipped_by=_decided_by(shipped, backend.mode),
            gate=gate.version if gate else _no_gate(shipped),
            threshold=gate.threshold if gate else None,
        )

    return app


def _database_answers(database_url: str) -> bool:
    """On a connection of its own, as the article routes do; no model is asked."""
    try:
        with psycopg.connect(
            database_url, autocommit=True, connect_timeout=_HEALTH_SECONDS
        ) as connection:
            connection.execute("SELECT 1")
    except psycopg.Error as error:
        # Its text names the server: only the kind of error is logged or told.
        _log.error("the database does not answer: %s", type(error).__name__)
        return False
    return True


def _no_gate(shipped: Shipped) -> str:
    refused = shipped.gate_refused
    because = f" ({refused}; it is not served)" if refused else ""
    return f"no gate: the verifier alone decides what is shown{because}"


def _decided_by(shipped: Shipped, mode: Mode) -> str:
    if shipped.decided:
        differs = f", but what is served {shipped.differs}" if shipped.differs else ""
        return f"reports/shipped.json{differs}"
    if mode == "live":
        return "experimental: nothing is decided yet"
    return "default, not yet decided"


def _event(name: str, data: StepEvent | Answered | ErrorEvent) -> ServerSentEvent:
    return ServerSentEvent(event=name, data=data)


def _plain(error: Exception) -> str:
    """What a client is told. An error's own text may hold internals and is not passed on."""
    _log.error("a run failed: %s", type(error).__name__)
    if isinstance(error, DailyLimit):
        return "The daily spending limit of this server is reached."
    if isinstance(error, BudgetExceeded):
        return "The spending limit of the project is reached."
    if isinstance(error, TransportError):
        return "The model service failed."
    return "The run failed."
