"""In-process sliding-window rate limiter.

Limits are per process. Run a single uvicorn worker so a caller cannot
multiply their budget by the worker count. State is intentionally not shared
across machines — this service does not have a database.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class RateLimitDecision:
    allowed: bool
    retry_after: int


class SlidingWindowRateLimiter:
    """Fixed-window counter approximated by timestamps inside the window."""

    def __init__(
        self,
        *,
        clock: Callable[[], float] | None = None,
        max_buckets: int = 50_000,
    ) -> None:
        self._clock = clock or time.monotonic
        self._max_buckets = max_buckets
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}

    def hit(self, bucket: str, *, limit: int, window_seconds: float) -> RateLimitDecision:
        """Record an attempt. ``limit <= 0`` disables the bucket."""
        if limit <= 0:
            return RateLimitDecision(allowed=True, retry_after=0)
        if window_seconds <= 0:
            raise ValueError("window_seconds must be > 0")

        now = float(self._clock())
        with self._lock:
            events = self._buckets.get(bucket)
            if events is None:
                if len(self._buckets) >= self._max_buckets:
                    self._drop_one_locked()
                events = deque()
                self._buckets[bucket] = events
            cutoff = now - window_seconds
            while events and events[0] <= cutoff:
                events.popleft()
            if len(events) >= limit:
                retry = int(math.ceil(events[0] + window_seconds - now))
                return RateLimitDecision(allowed=False, retry_after=max(1, retry))
            events.append(now)
            return RateLimitDecision(allowed=True, retry_after=0)

    def _drop_one_locked(self) -> None:
        """Forget one bucket so a flood of subject ids cannot grow without bound."""
        stale = next(iter(self._buckets), None)
        if stale is not None:
            del self._buckets[stale]
