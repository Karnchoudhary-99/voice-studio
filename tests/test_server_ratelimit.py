"""Unit tests for server rate-limit resolution — pure, no socket binding."""

import pytest

from voice_studio.ratelimit import DEFAULT_RATE_LIMIT, RATE_LIMIT_ENV_VAR
from voice_studio.server import resolve_rate_limit


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(RATE_LIMIT_ENV_VAR, raising=False)


def test_no_flag_or_env_means_default():
    assert resolve_rate_limit() == DEFAULT_RATE_LIMIT
    assert resolve_rate_limit() == 120


def test_flag_wins_over_environment(monkeypatch):
    monkeypatch.setenv(RATE_LIMIT_ENV_VAR, "30")
    assert resolve_rate_limit(5) == 5


def test_environment_limit_is_used_when_no_flag(monkeypatch):
    monkeypatch.setenv(RATE_LIMIT_ENV_VAR, "30")
    assert resolve_rate_limit() == 30


def test_blank_environment_means_default(monkeypatch):
    monkeypatch.setenv(RATE_LIMIT_ENV_VAR, "   ")
    assert resolve_rate_limit() == DEFAULT_RATE_LIMIT


def test_zero_disables_limiting(monkeypatch):
    assert resolve_rate_limit(0) == 0
    monkeypatch.setenv(RATE_LIMIT_ENV_VAR, "0")
    assert resolve_rate_limit() == 0


def test_negative_flag_rejected():
    with pytest.raises(ValueError, match="non-negative"):
        resolve_rate_limit(-1)


def test_non_integer_environment_rejected(monkeypatch):
    monkeypatch.setenv(RATE_LIMIT_ENV_VAR, "many")
    with pytest.raises(ValueError, match="non-negative integer"):
        resolve_rate_limit()


def test_negative_environment_rejected(monkeypatch):
    monkeypatch.setenv(RATE_LIMIT_ENV_VAR, "-10")
    with pytest.raises(ValueError, match="non-negative integer"):
        resolve_rate_limit()
