"""How far the corpus knows the law."""

from datetime import date


def past_horizon(on: date, horizon: date) -> bool:
    """The corpus knows the law up to `horizon`, that day included."""
    return on > horizon
