"""Errors of the budgeted client. None of them ever carries the API key."""

from collections.abc import Mapping


class UnknownModel(Exception):
    def __init__(self, model: str) -> None:
        super().__init__(f"no price for model {model!r}")


class MissingKey(Exception):
    pass


class RecordingMissing(Exception):
    def __init__(self, stage: str, key: str) -> None:
        super().__init__(f"no recording for stage {stage!r}, key {key}")


class BudgetExceeded(Exception):
    """All amounts are in nano-dollars."""

    def __init__(self, *, settled: int, open: int, requested: int, limit: int) -> None:
        super().__init__(
            f"budget exceeded (nano-dollars): {settled} settled + {open} open "
            f"+ {requested} requested > {limit}"
        )
        self.settled = settled
        self.open = open
        self.requested = requested


class TransportError(Exception):
    pass


class RetryableStatus(TransportError):
    """429 or 5xx: the server refused the work, so nothing is billed."""

    def __init__(self, status: int, message: str, *, retry_after: float | None = None) -> None:
        super().__init__(f"HTTP {status}: {message}")
        self.status = status
        self.retry_after = retry_after


class RequestRejected(TransportError):
    """Any other 4xx: sending the same request again cannot succeed."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"HTTP {status}: {message}")
        self.status = status


class OutcomeUnknown(TransportError):
    """Timeout or dropped connection: the request may have been processed and billed."""


class BatchItemsFailed(Exception):
    """Raised after every successful item of the batch has been recorded."""

    def __init__(self, failures: Mapping[str, str]) -> None:
        self.keys = list(failures)
        details = ", ".join(f"{key} ({reason})" for key, reason in failures.items())
        super().__init__(f"{len(failures)} batch items failed: {details}")
