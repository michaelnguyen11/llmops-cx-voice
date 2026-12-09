"""Counts-only progress lines for the long build stages (task 1.7). Never logs text."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable, Iterator
from typing import TypeVar

log = logging.getLogger(__name__)
T = TypeVar("T")

EVERY_FRACTION = 0.05
EVERY_SECONDS = 60.0


class Progress:
    """Logs ``<label>: N/M conversations`` about every 5% or every 60 s, and at the end."""

    def __init__(
        self,
        label: str,
        total: int,
        *,
        emit: Callable[[str], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        unit: str = "conversations",
    ):
        self._label, self._total, self._unit = label, total, unit
        self._emit = emit or (lambda m: log.info("%s", m))
        self._clock = clock
        self._done = 0
        self._last_done = 0
        self._last_t = clock()

    def advance(self, n: int = 1) -> None:
        self._done += n
        due_count = self._done - self._last_done >= max(1, int(self._total * EVERY_FRACTION))
        if self._done >= self._total or due_count or self._clock() - self._last_t >= EVERY_SECONDS:
            self._flush()

    def _flush(self) -> None:
        self._emit(f"{self._label}: {self._done}/{self._total} {self._unit}")
        self._last_done, self._last_t = self._done, self._clock()

    def wrap(self, items: Iterable[T]) -> Iterator[T]:
        """Yield ``items`` and count each one as it is consumed."""
        for item in items:
            yield item
            self.advance()
