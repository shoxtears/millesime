"""Replay a recorded reply, or reserve its worst-case cost, send, settle and record."""

import random
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

from millesime.config import Settings
from millesime.llm.errors import (
    BatchItemsFailed,
    OutcomeUnknown,
    RecordingMissing,
    RequestRejected,
    RetryableStatus,
)
from millesime.llm.ledger import OpenBatch, SpendLedger
from millesime.llm.messages import LLMRequest, LLMResponse
from millesime.llm.prices import cost_nanousd, worst_case_input_tokens
from millesime.llm.records import Recording, RecordStore
from millesime.llm.transport import AnthropicTransport, RawReply, Transport

_ATTEMPTS = 4
_SEND_TIMEOUT_SECONDS = 600.0
_MAX_BACKOFF_SECONDS = 30.0
# A longer `retry-after` is not waited for, and sending earlier would only be refused again.
_MAX_RETRY_AFTER_SECONDS = 60.0


class Cancelled(Exception):
    """The client went away."""


class LLM:
    def __init__(
        self,
        *,
        mode: Literal["replay", "live"],
        ledger: SpendLedger | None,
        records: RecordStore,
        transport: Transport | None = None,
    ) -> None:
        if mode == "live" and ledger is None:
            raise ValueError("live mode needs a spend ledger")
        self._live_ledger = ledger if mode == "live" else None
        self._records = records
        self._transport = transport
        self._transport_lock = threading.Lock()

    def call(self, request: LLMRequest, *, cancelled: threading.Event | None = None) -> LLMResponse:
        """Setting `cancelled` ends a wait between attempts and raises `Cancelled`."""
        recording = self._records.get(request.key())
        if recording is not None:
            return _response(recording, replayed=True)
        if self._live_ledger is None:
            raise RecordingMissing(request.stage, request.key())
        return self._send(request, self._live_ledger, cancelled)

    def map(self, requests: Sequence[LLMRequest], *, workers: int = 8) -> list[LLMResponse]:
        unique = {request.key(): request for request in requests}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {key: pool.submit(self.call, request) for key, request in unique.items()}
            try:
                responses = {key: future.result() for key, future in futures.items()}
            except BaseException:
                pool.shutdown(cancel_futures=True)
                raise
        return [responses[request.key()] for request in requests]

    def batch(
        self, requests: Sequence[LLMRequest], *, poll_seconds: float = 30
    ) -> list[LLMResponse]:
        """Responses in input order. Running it again resumes what was already submitted.

        Latency is recorded as 0: the time a batch waits says nothing about one request.
        """
        unique = {request.key(): request for request in requests}
        responses: dict[str, LLMResponse] = {}
        for key in unique:
            recording = self._records.get(key)
            if recording is not None:
                responses[key] = _response(recording, replayed=True)

        ledger = self._live_ledger
        if ledger is None:
            for key, request in unique.items():
                if key not in responses:
                    raise RecordingMissing(request.stage, key)
        else:
            pending = ledger.open_batches(unique)
            covered = {key for batch in pending for key in batch.requests}
            missing = [r for k, r in unique.items() if k not in responses and k not in covered]
            pending += self._submit(missing, ledger)
            failures: dict[str, str] = {}
            for batch in pending:
                done, failed = self._finish(batch, ledger, poll_seconds)
                responses |= done
                failures |= {key: reason for key, reason in failed.items() if key in unique}
            if failures:
                raise BatchItemsFailed(failures)
        return [responses[request.key()] for request in requests]

    def _send(
        self, request: LLMRequest, ledger: SpendLedger, cancelled: threading.Event | None
    ) -> LLMResponse:
        """The recorded latency is that of the successful attempt, without earlier ones or waits."""
        bound = cost_nanousd(request.model, worst_case_input_tokens(request), request.max_tokens)
        transport = self._connected()
        attempt = 0
        while True:
            attempt += 1
            reservation = ledger.reserve(request.stage, request.model, "call", bound)
            started = time.monotonic()
            try:
                reply = transport.send(request, timeout=_SEND_TIMEOUT_SECONDS)
                break
            except RetryableStatus as error:
                ledger.release(reservation)
                asked = error.retry_after
                if attempt == _ATTEMPTS or (asked or 0) > _MAX_RETRY_AFTER_SECONDS:
                    raise
                delay = _backoff(attempt) if asked is None else max(0.0, asked)
            except RequestRejected:
                ledger.release(reservation)
                raise
            except BaseException as error:
                # The server may have done the work, so the whole reservation counts as spent.
                ledger.settle(reservation, bound)
                if not isinstance(error, OutcomeUnknown) or attempt == _ATTEMPTS:
                    raise
                delay = _backoff(attempt)
            if cancelled is None:
                time.sleep(delay)
            elif cancelled.wait(delay):
                raise Cancelled

        latency_ms = round((time.monotonic() - started) * 1000)
        cost = cost_nanousd(request.model, reply.input_tokens, reply.output_tokens)
        ledger.settle(reservation, cost)
        return _response(self._record(request, reply, cost, latency_ms), replayed=False)

    def _submit(self, requests: Sequence[LLMRequest], ledger: SpendLedger) -> list[OpenBatch]:
        """One batch and one reservation per stage and model, so that spend stays attributed."""
        groups: dict[tuple[str, str], list[LLMRequest]] = {}
        for request in requests:
            groups.setdefault((request.stage, request.model), []).append(request)

        submitted: list[OpenBatch] = []
        for (stage, model), group in groups.items():
            transport = self._connected()
            bound = sum(
                cost_nanousd(model, worst_case_input_tokens(r), r.max_tokens, batch=True)
                for r in group
            )
            reservation = ledger.reserve(stage, model, "batch", bound, requests=group)
            by_key = {request.key(): request for request in group}
            try:
                batch_id = transport.submit_batch(by_key)
            except (RetryableStatus, RequestRejected):
                ledger.release(reservation)
                raise
            except BaseException:
                ledger.settle(reservation, bound)
                raise
            ledger.set_batch_id(reservation, batch_id)
            submitted.append(OpenBatch(reservation, batch_id, by_key))
        return submitted

    def _finish(
        self, batch: OpenBatch, ledger: SpendLedger, poll_seconds: float
    ) -> tuple[dict[str, LLMResponse], dict[str, str]]:
        transport = self._connected()
        while not transport.batch_ended(batch.batch_id):
            time.sleep(poll_seconds)

        done: dict[str, LLMResponse] = {}
        failed = {key: "no result" for key in batch.requests}
        total = 0
        for item in transport.batch_results(batch.batch_id):
            request = batch.requests[item.custom_id]
            if item.reply is None:
                failed[item.custom_id] = item.error or "failed"
                continue
            cost = cost_nanousd(
                request.model, item.reply.input_tokens, item.reply.output_tokens, batch=True
            )
            total += cost
            recording = self._record(request, item.reply, cost, latency_ms=0)
            done[item.custom_id] = _response(recording, replayed=False)
            del failed[item.custom_id]
        ledger.settle(batch.reservation_id, total)
        return done, failed

    def _connected(self) -> Transport:
        """Build the real transport on first use, so that replay never needs a key."""
        with self._transport_lock:
            if self._transport is None:
                self._transport = AnthropicTransport(Settings.load().env_file)
            return self._transport

    def _record(
        self, request: LLMRequest, reply: RawReply, cost: int, latency_ms: int
    ) -> Recording:
        recording = Recording(
            key=request.key(),
            request=request.model_dump(mode="json", exclude={"stage"}),
            text=reply.text,
            stop_reason=reply.stop_reason,
            input_tokens=reply.input_tokens,
            output_tokens=reply.output_tokens,
            cost_nanousd=cost,
            latency_ms=latency_ms,
        )
        self._records.put(recording)
        return recording


def _response(recording: Recording, *, replayed: bool) -> LLMResponse:
    return LLMResponse(
        key=recording.key,
        model=str(recording.request["model"]),
        text=recording.text,
        stop_reason=recording.stop_reason,
        input_tokens=recording.input_tokens,
        output_tokens=recording.output_tokens,
        cost_nanousd=recording.cost_nanousd,
        latency_ms=recording.latency_ms,
        replayed=replayed,
    )


def _backoff(attempt: int) -> float:
    return min(_MAX_BACKOFF_SECONDS, 2.0 ** (attempt - 1)) * random.uniform(0.5, 1.5)
