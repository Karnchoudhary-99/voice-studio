"""Demo API rate limiting — in-process, no socket.

Three acts through the pure :class:`voice_studio.api.VoiceStudioApi`
handler, with a small budget (3 requests per minute) so the limit
is visible without waiting: a client that spends its budget gets
429 with a ``Retry-After`` header, a second client is unaffected,
and the budget returns when the window expires. ``GET /health``
never spends budget. The live-server version (curl against
``voice-studio serve --rate-limit 3``) behaves the same.

Usage: python examples/ratelimit_demo.py
"""

from __future__ import annotations

import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from voice_studio.api import Request, VoiceStudioApi
from voice_studio.library import VoiceLibrary
from voice_studio.ratelimit import RateLimiter


def _call(api, method, path, headers=None, client=""):
    response = api.handle(Request(method=method, path=path, headers=headers or {}, client=client))
    return response.status, response.payload, response.headers


def _check(result, expected, label):
    status, _payload, _headers = result
    assert status == expected, (label, status, expected)
    print(f"  {label}: {status} (expected {expected})")


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        library = os.path.join(tmp, "library")

        print("Act 1 — one client spends its 3-request budget:")
        api = VoiceStudioApi(VoiceLibrary(library), rate_limit=3)
        for i in range(1, 4):
            _check(_call(api, "GET", "/v1/voices"), 200, f"GET /v1/voices #{i}")
        status, payload, headers = _call(api, "GET", "/v1/voices")
        assert status == 429, (status, payload)
        print("  GET /v1/voices #4: 429 (expected 429)")
        print(f"    payload: {payload}")
        print(f"    Retry-After header: {headers.get('Retry-After')}s")
        _check(_call(api, "GET", "/health"), 200, "GET /health (exempt)")

        print("Act 2 — a second client has its own budget:")
        api2 = VoiceStudioApi(VoiceLibrary(library), rate_limit=3)
        _check(_call(api2, "GET", "/v1/voices", client="10.0.0.1"), 200, "client 10.0.0.1 #1")
        _check(_call(api2, "GET", "/v1/voices", client="10.0.0.1"), 200, "client 10.0.0.1 #2")
        _check(_call(api2, "GET", "/v1/voices", client="10.0.0.1"), 200, "client 10.0.0.1 #3")
        _check(_call(api2, "GET", "/v1/voices", client="10.0.0.1"), 429, "client 10.0.0.1 #4")
        _check(_call(api2, "GET", "/v1/voices", client="10.0.0.2"), 200, "client 10.0.0.2 #1")

        print("Act 3 — the budget returns when the window expires:")
        fast = VoiceStudioApi(
            VoiceLibrary(library),
            rate_limiter=RateLimiter(1, window_seconds=1.0),
        )
        _check(_call(fast, "GET", "/v1/voices"), 200, "GET /v1/voices #1")
        _check(_call(fast, "GET", "/v1/voices"), 429, "GET /v1/voices #2")
        print("  waiting 1.1s for the window to expire...")
        time.sleep(1.1)
        _check(_call(fast, "GET", "/v1/voices"), 200, "GET /v1/voices after expiry")

        print("Act 4 — a bad token still gets 401, never 429:")
        locked = VoiceStudioApi(VoiceLibrary(library), token="alpha", rate_limit=1)
        good = {"authorization": "Bearer alpha"}
        _check(_call(locked, "GET", "/v1/voices", good), 200, "good token #1")
        _check(_call(locked, "GET", "/v1/voices", good), 429, "good token #2 (limited)")
        bad = {"authorization": "Bearer beta"}
        _check(_call(locked, "GET", "/v1/voices", bad), 401, "bad token (auth first)")
        print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
