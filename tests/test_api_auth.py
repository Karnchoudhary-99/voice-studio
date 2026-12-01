"""Unit tests for API token authentication — pure handler, no sockets."""

import pytest

from voice_studio.api import Request, VoiceStudioApi
from voice_studio.library import VoiceLibrary

TOKEN = "studio-secret-token"


@pytest.fixture
def open_api(tmp_path):
    return VoiceStudioApi(VoiceLibrary(tmp_path / "library"))


@pytest.fixture
def locked_api(tmp_path):
    return VoiceStudioApi(VoiceLibrary(tmp_path / "library"), token=TOKEN)


def _call(api, method, path, headers=None):
    return api.handle(Request(method=method, path=path, headers=headers or {}))


def test_open_api_needs_no_token(open_api):
    assert _call(open_api, "GET", "/v1/voices").status == 200


def test_empty_token_means_open_api(tmp_path):
    api = VoiceStudioApi(VoiceLibrary(tmp_path / "library"), token="")
    assert _call(api, "GET", "/v1/voices").status == 200


def test_locked_api_rejects_missing_token(locked_api):
    response = _call(locked_api, "GET", "/v1/voices")
    assert response.status == 401
    assert response.payload == {"error": "unauthorized"}


def test_locked_api_rejects_wrong_token(locked_api):
    response = _call(
        locked_api, "GET", "/v1/voices", {"authorization": "Bearer not-the-token"}
    )
    assert response.status == 401
    assert response.payload == {"error": "unauthorized"}


def test_locked_api_rejects_non_bearer_scheme(locked_api):
    response = _call(
        locked_api, "GET", "/v1/voices", {"authorization": f"Basic {TOKEN}"}
    )
    assert response.status == 401


def test_locked_api_rejects_bare_token_without_scheme(locked_api):
    response = _call(locked_api, "GET", "/v1/voices", {"authorization": TOKEN})
    assert response.status == 401


def test_locked_api_accepts_correct_bearer_token(locked_api):
    response = _call(
        locked_api, "GET", "/v1/voices", {"authorization": f"Bearer {TOKEN}"}
    )
    assert response.status == 200
    assert response.payload == {"voices": []}


def test_bearer_scheme_is_case_insensitive(locked_api):
    response = _call(
        locked_api, "GET", "/v1/voices", {"authorization": f"bEaReR {TOKEN}"}
    )
    assert response.status == 200


def test_auth_runs_before_routing(locked_api):
    # An unknown /v1/* route is 401 without a token, not 404: the
    # guard must not leak which routes exist.
    assert _call(locked_api, "GET", "/v1/nope").status == 401
    response = _call(
        locked_api, "GET", "/v1/nope", {"authorization": f"Bearer {TOKEN}"}
    )
    assert response.status == 404


def test_health_stays_public_when_locked(locked_api):
    assert _call(locked_api, "GET", "/health").status == 200


def test_web_ui_page_stays_public_when_locked(locked_api):
    response = _call(locked_api, "GET", "/")
    assert response.status == 200
    assert response.content_type.startswith("text/html")


def test_write_routes_need_the_token_too(locked_api):
    assert _call(locked_api, "POST", "/v1/analyze", {}).status == 401
    assert _call(locked_api, "DELETE", "/v1/voices/alice", {}).status == 401


def test_bearer_token_parsing():
    assert Request("GET", "/", headers={}).bearer_token() is None
    assert Request("GET", "/", headers={"authorization": "Bearer abc"}).bearer_token() == "abc"
    assert Request("GET", "/", headers={"authorization": "Bearer  abc  "}).bearer_token() == "abc"
    assert Request("GET", "/", headers={"authorization": "Bearer"}).bearer_token() is None
    assert Request("GET", "/", headers={"authorization": "Basic abc"}).bearer_token() is None
