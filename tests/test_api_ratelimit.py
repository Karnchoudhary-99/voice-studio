"""Unit tests for API rate limiting — pure handler, no sockets.

A small limiter (2 requests per 60-second window) with a fake clock
keeps the tests fast and deterministic: no sleeping, no sockets.
"""

import pytest

from voice_studio.api import Request, VoiceStudioApi
from voice_studio.library import VoiceLibrary
from voice_studio.ratelimit import RateLimiter


class FakeClock:
    """A monotonic clock the test moves by hand."""

    def __init__(self) -> None:
        self.now = 5000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def limited_api(tmp_path, clock):
    limiter = RateLimiter(2, window_seconds=60.0, clock=clock)
    return VoiceStudioApi(VoiceLibrary(tmp_path / "library"), rate_limiter=limiter)


@pytest.fixture
def locked_limited_api(tmp_path, clock):
    limiter = RateLimiter(2, window_seconds=60.0, clock=clock)
    return VoiceStudioApi(VoiceLibrary(tmp_path / "library"), token="alpha", rate_limiter=limiter)


def _call(api, method, path, headers=None, client=""):
    return api.handle(Request(method=method, path=path, headers=headers or {}, client=client))


def test_allows_requests_within_budget(limited_api):
    assert _call(limited_api, "GET", "/v1/voices").status == 200
    assert _call(limited_api, "GET", "/v1/voices").status == 200


def test_third_request_gets_429_with_retry_after(limited_api):
    _call(limited_api, "GET", "/v1/voices")
    _call(limited_api, "GET", "/v1/voices")
    response = _call(limited_api, "GET", "/v1/voices")
    assert response.status == 429
    assert response.payload["error"] == "rate_limited"
    assert response.payload["retry_after"] == 60
    assert response.headers == {"Retry-After": "60"}


def test_budget_returns_when_the_window_expires(limited_api, clock):
    _call(limited_api, "GET", "/v1/voices")
    _call(limited_api, "GET", "/v1/voices")
    assert _call(limited_api, "GET", "/v1/voices").status == 429
    clock.advance(60)
    assert _call(limited_api, "GET", "/v1/voices").status == 200


def test_health_and_web_ui_are_exempt(limited_api):
    for _ in range(5):
        assert _call(limited_api, "GET", "/health").status == 200
        assert _call(limited_api, "GET", "/").status == 200
    # The exempt routes never spent budget.
    assert _call(limited_api, "GET", "/v1/voices").status == 200


def test_auth_failure_is_answered_before_the_limiter(locked_limited_api):
    # Spend the good token's whole budget, then a bad token must
    # still get 401 (not 429): auth runs before the limiter, so
    # guessing tokens never spends budget and never hides behind it.
    good = {"authorization": "Bearer alpha"}
    assert _call(locked_limited_api, "GET", "/v1/voices", good).status == 200
    assert _call(locked_limited_api, "GET", "/v1/voices", good).status == 200
    assert _call(locked_limited_api, "GET", "/v1/voices", good).status == 429
    bad = {"authorization": "Bearer beta"}
    assert _call(locked_limited_api, "GET", "/v1/voices", bad).status == 401
    # Unauthenticated requests never reach the limiter either.
    assert _call(locked_limited_api, "GET", "/v1/voices").status == 401


def test_presented_token_gets_its_own_budget(limited_api):
    # The budget key is the presented token when one is given, so a
    # caller that presents a token does not share the anonymous
    # client's budget (and vice versa).
    token = {"authorization": "Bearer gamma"}
    assert _call(limited_api, "GET", "/v1/voices", token).status == 200
    assert _call(limited_api, "GET", "/v1/voices", token).status == 200
    assert _call(limited_api, "GET", "/v1/voices", token).status == 429
    # The anonymous client still has its full budget.
    assert _call(limited_api, "GET", "/v1/voices").status == 200
    assert _call(limited_api, "GET", "/v1/voices").status == 200
    assert _call(limited_api, "GET", "/v1/voices").status == 429


def test_clients_have_independent_budgets_without_a_token(limited_api):
    assert _call(limited_api, "GET", "/v1/voices", client="10.0.0.1").status == 200
    assert _call(limited_api, "GET", "/v1/voices", client="10.0.0.1").status == 200
    assert _call(limited_api, "GET", "/v1/voices", client="10.0.0.1").status == 429
    # A different address is untouched by the first one's burst.
    assert _call(limited_api, "GET", "/v1/voices", client="10.0.0.2").status == 200


def test_zero_limit_disables_limiting(tmp_path):
    api = VoiceStudioApi(VoiceLibrary(tmp_path / "library"), rate_limit=0)
    for _ in range(50):
        assert _call(api, "GET", "/v1/voices").status == 200


def test_default_limit_is_120_per_minute(tmp_path):
    api = VoiceStudioApi(VoiceLibrary(tmp_path / "library"))
    assert api.rate_limiter.limit == 120
    assert api.rate_limiter.enabled


def test_negative_rate_limit_rejected(tmp_path):
    with pytest.raises(ValueError, match="non-negative"):
        VoiceStudioApi(VoiceLibrary(tmp_path / "library"), rate_limit=-5)
