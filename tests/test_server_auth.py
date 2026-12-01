"""Unit tests for server token resolution — pure, no socket binding."""

import os

import pytest

from voice_studio.server import TOKEN_ENV_VAR, resolve_token


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(TOKEN_ENV_VAR, raising=False)


def test_no_token_anywhere_means_open_api():
    assert resolve_token() is None


def test_flag_wins_over_environment(monkeypatch):
    monkeypatch.setenv(TOKEN_ENV_VAR, "env-token")
    assert resolve_token("flag-token") == "flag-token"


def test_environment_token_is_used_when_no_flag(monkeypatch):
    monkeypatch.setenv(TOKEN_ENV_VAR, "env-token")
    assert resolve_token() == "env-token"


def test_blank_flag_falls_through_to_environment(monkeypatch):
    monkeypatch.setenv(TOKEN_ENV_VAR, "env-token")
    assert resolve_token("   ") == "env-token"


def test_blank_environment_means_open_api(monkeypatch):
    monkeypatch.setenv(TOKEN_ENV_VAR, "   ")
    assert resolve_token() is None


def test_token_is_stripped():
    assert resolve_token("  padded-token  ") == "padded-token"
