"""Unit tests for the fixed-window rate limiter — pure, no sockets."""

import threading

import pytest

from voice_studio.ratelimit import RateLimiter


class FakeClock:
    """A monotonic clock the test moves by hand."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_zero_limit_disables_limiting():
    limiter = RateLimiter(0)
    assert not limiter.enabled
    for _ in range(1000):
        assert limiter.allow("anyone").allowed


def test_negative_limit_rejected():
    with pytest.raises(ValueError, match="non-negative"):
        RateLimiter(-1)


def test_non_positive_window_rejected():
    with pytest.raises(ValueError, match="positive"):
        RateLimiter(10, window_seconds=0)


def test_allows_up_to_the_limit_then_denies():
    clock = FakeClock()
    limiter = RateLimiter(3, window_seconds=60.0, clock=clock)
    assert limiter.allow("alice").allowed
    assert limiter.allow("alice").allowed
    assert limiter.allow("alice").allowed
    denied = limiter.allow("alice")
    assert not denied.allowed
    # Denied inside the window: retry_after is within the window.
    assert 1 <= denied.retry_after <= 60


def test_retry_after_shrinks_as_the_window_ages():
    clock = FakeClock()
    limiter = RateLimiter(1, window_seconds=60.0, clock=clock)
    assert limiter.allow("alice").allowed
    assert limiter.allow("alice").retry_after == 60
    clock.advance(50)
    assert limiter.allow("alice").retry_after == 10
    clock.advance(9.5)
    assert limiter.allow("alice").retry_after == 1


def test_window_expiry_resets_the_budget():
    clock = FakeClock()
    limiter = RateLimiter(2, window_seconds=60.0, clock=clock)
    assert limiter.allow("alice").allowed
    assert limiter.allow("alice").allowed
    assert not limiter.allow("alice").allowed
    clock.advance(60)
    assert limiter.allow("alice").allowed
    assert limiter.allow("alice").allowed
    assert not limiter.allow("alice").allowed


def test_keys_have_independent_budgets():
    clock = FakeClock()
    limiter = RateLimiter(1, window_seconds=60.0, clock=clock)
    assert limiter.allow("alice").allowed
    assert not limiter.allow("alice").allowed
    # Bob is untouched by Alice's burst.
    assert limiter.allow("bob").allowed
    assert not limiter.allow("bob").allowed


def test_reset_forgets_one_key_or_all():
    clock = FakeClock()
    limiter = RateLimiter(1, window_seconds=60.0, clock=clock)
    assert limiter.allow("alice").allowed
    assert limiter.allow("bob").allowed
    limiter.reset("alice")
    assert limiter.allow("alice").allowed
    assert not limiter.allow("bob").allowed
    limiter.reset()
    assert limiter.allow("bob").allowed


def test_concurrent_bursts_never_exceed_the_limit():
    limiter = RateLimiter(100, window_seconds=60.0)
    allowed = []

    def burst() -> None:
        for _ in range(20):
            allowed.append(limiter.allow("shared").allowed)

    threads = [threading.Thread(target=burst) for _ in range(10)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    # 200 attempts against a budget of 100: exactly 100 get in.
    assert allowed.count(True) == 100
    assert allowed.count(False) == 100
