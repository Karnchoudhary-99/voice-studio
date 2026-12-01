"""Demo API token authentication — in-process, no socket.

Three acts through the pure :class:`voice_studio.api.VoiceStudioApi`
handler: an open server answers everything, a token-locked server
answers 401 to every ``/v1/*`` call without (or with the wrong)
Bearer token while ``GET /`` and ``GET /health`` stay public, and
the right token opens the whole API again. The live-server version
of this tour (curl against ``voice-studio serve --token ...``) is
``examples/api.sh``.

Usage: python examples/auth_demo.py
"""

from __future__ import annotations

import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from voice_studio.api import Request, VoiceStudioApi
from voice_studio.library import VoiceLibrary

TOKEN = "demo-token-123"


def _call(api, method, path, headers=None):
    response = api.handle(Request(method=method, path=path, headers=headers or {}))
    return response.status, response.payload


def _check(result, expected, label):
    status, _payload = result
    assert status == expected, (label, status, expected)
    print(f"  {label}: {status} (expected {expected})")


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        library = os.path.join(tmp, "library")

        print("Act 1 — open server (no token configured):")
        open_api = VoiceStudioApi(VoiceLibrary(library))
        _check(_call(open_api, "GET", "/v1/voices"), 200, "GET /v1/voices")

        print("Act 2 — token-locked server:")
        locked_api = VoiceStudioApi(VoiceLibrary(library), token=TOKEN)
        _check(_call(locked_api, "GET", "/v1/voices"), 401, "GET /v1/voices, no token")
        _check(
            _call(
                locked_api,
                "GET",
                "/v1/voices",
                {"authorization": "Bearer wrong-token"},
            ),
            401,
            "GET /v1/voices, wrong token",
        )
        _check(
            _call(locked_api, "GET", "/v1/voices", {"authorization": "Basic abc"}),
            401,
            "GET /v1/voices, non-Bearer scheme",
        )
        _check(_call(locked_api, "GET", "/health"), 200, "GET /health stays public")
        _check(_call(locked_api, "GET", "/"), 200, "GET / (Web UI) stays public")

        print("Act 3 — the right Bearer token:")
        _check(
            _call(
                locked_api,
                "GET",
                "/v1/voices",
                {"authorization": f"Bearer {TOKEN}"},
            ),
            200,
            "GET /v1/voices, correct token",
        )

        print("Auth demo passed: 401 without the token, 200 with it.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
