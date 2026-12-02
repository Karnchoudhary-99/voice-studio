"""Per-key fixed-window rate limiting for the studio API.

A client that hammers ``/v1/speak`` can starve every other caller —
synthesis is CPU-bound, so one hot loop is a denial of service for
the whole studio. The limiter caps how many ``/v1/*`` requests one
key may make per minute and answers the rest with HTTP 429 plus a
``Retry-After`` header, so a well-behaved client can back off
instead of guessing.

Keys are per Bearer <redacted> when the API runs with a token (each
token gets its own budget) and per client address otherwise. The
window is fixed: the first request in a window starts a 60-second
clock, and the count resets when the clock expires — simple,
predictable, and honest about its burst behaviour (a key may use
its whole budget in the first second of a window, then waits).

The limiter is stdlib only and thread-safe (the HTTP server is a
:class:`http.server.ThreadingHTTPServer`), and takes an injectable
clock so tests can move time without sleeping.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass

# Requests per minute per key when the server runs with no explicit
# limit. 120 is generous for interactive use (a REPL or Web UI user
# makes a handful of calls a minute) and still bounds a runaway
# loop to two synthesis jobs a second at most.
DEFAULT_RATE_LIMIT = 120

# Environment variable the CLI falls back to when no --rate-limit
# flag is given.
RATE_LIMIT_ENV_VAR = "VOICE_STUDIO_RATE_LIMIT"


@dataclass(frozen=True)
class RateLimitResult:
    """The verdict for one request: allowed, or denied until when."""

    allowed: bool
    # Seconds until the current window resets; 0 when the request
    # was allowed. Rounded up, so a client that waits this long is
    # guaranteed a fresh window.
    retry_after: int = 0


class RateLimiter:
    """A thread-safe fixed-window limiter, one budget per key.

    ``limit_per_minute`` is the budget; 0 disables limiting entirely
    (every request allowed, no state kept). ``window_seconds`` is
    the window length — 60 by default, shorter in tests.
    """

    def __init__(
        self,
        limit_per_minute: int,
        window_seconds: float = 60.0,
        clock: object = time.monotonic,
    ) -> None:
        if limit_per_minute < 0:
            raise ValueError("rate limit must be a non-negative integer")
        if window_seconds <= 0:
            raise ValueError("rate-limit window must be positive")
        self.limit = limit_per_minute
        self.window_seconds = window_seconds
        self._clock = clock  # type: ignore[assignment]
        self._lock = threading.Lock()
        # key -> (window_start_monotonic, requests_in_window)
        self._counts: dict[str, tuple[float, int]] = {}

    @property
    def enabled(self) -> bool:
        """False when the limit is 0 — the limiter is a pass-through."""
        return self.limit > 0

    def allow(self, key: str) -> RateLimitResult:
        """Spend one request from ``key``'s budget, if any remains."""
        if not self.enabled:
            return RateLimitResult(True, 0)
        now = self._clock()
        with self._lock:
            start, count = self._counts.get(key, (now, 0))
            if now - start >= self.window_seconds:
                # The window expired: start a fresh one.
                start, count = now, 0
            if count < self.limit:
                self._counts[key] = (start, count + 1)
                return RateLimitResult(True, 0)
            retry_after = max(1, math.ceil(self.window_seconds - (now - start)))
            return RateLimitResult(False, retry_after)

    def reset(self, key: str | None = None) -> None:
        """Forget stored counts — one key, or all of them.

        Mostly a test helper; a fresh window also arrives on its own
        once the clock moves past it.
        """
        with self._lock:
            if key is None:
                self._counts.clear()
            else:
                self._counts.pop(key, None)
