# Voice Cloning Studio — API rate limiting baseline

Measured 2026-12-02 with `python examples/ratelimit_demo.py`
(in-process, pure handler — no socket) and the new test suites.

| check | result |
| --- | --- |
| budget 3/min, 4th request | 429 `{"error": "rate_limited", "retry_after": 60}`, `Retry-After: 60` |
| `GET /health` while limited | 200 (exempt, never spends budget) |
| second client address | own 3-request budget, unaffected by the first |
| 1-second window, request after 1.1 s | 200 (budget returns on expiry) |
| token-locked server, good token past budget | 429; bad token still 401 (auth runs first) |
| `RateLimiter(0)` | every request allowed (limiting off) |
| 200 concurrent attempts, budget 100 | exactly 100 allowed, 100 denied |

Defaults: **120 requests/minute per key** (`--rate-limit N` /
`VOICE_STUDIO_RATE_LIMIT`, 0 disables). Keys are per Bearer value
when one is presented, else per client address. `GET /` and
`GET /health` are exempt. The window is fixed at 60 seconds: a key
may spend its whole budget in the first second of a window and then
waits for the next one — simple and predictable, and honest about
its burst behaviour. A fixed window was chosen over a token bucket
deliberately: the failure mode (a short burst, then a wait) is
obvious to the caller from `retry_after`, and there is no hidden
refill rate to tune.
