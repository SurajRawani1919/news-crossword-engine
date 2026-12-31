"""Retry with exponential backoff."""
from __future__ import annotations

import time
from typing import Callable, TypeVar

from app.utils.logger import get_logger

T = TypeVar("T")
log = get_logger(__name__)


def with_retry(
    call: Callable[[], T],
    attempts: int,
    retry_on: tuple[type[Exception], ...],
    base_delay: float = 2.0,
    what: str = "call",
) -> T:
    """Run call, retrying the given errors; the last error propagates."""
    for attempt in range(1, attempts + 1):
        try:
            return call()
        except retry_on as error:
            if attempt == attempts:
                raise
            delay = base_delay * 2 ** (attempt - 1)
            log.warning("%s failed (%s: %s); retry %d in %.0fs",
                        what, type(error).__name__, str(error)[:300], attempt, delay)
            time.sleep(delay)
    raise AssertionError("unreachable")
