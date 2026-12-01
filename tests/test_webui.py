"""Unit tests for the browser Web UI — pure handler, no socket binding."""

import pytest

from voice_studio.api import Request, VoiceStudioApi
from voice_studio.library import VoiceLibrary
from voice_studio.webui import WEBUI_HTML


@pytest.fixture
def api(tmp_path):
    return VoiceStudioApi(VoiceLibrary(tmp_path / "library"))


def _call(api, method, path):
    return api.handle(Request(method=method, path=path))


def test_root_serves_the_web_ui(api):
    response = _call(api, "GET", "/")
    assert response.status == 200
    assert response.content_type == "text/html; charset=utf-8"
    assert response.raw_body is not None
    html = response.raw_body.decode("utf-8")
    assert html == WEBUI_HTML
    assert "<title>Voice Cloning Studio</title>" in html
    assert html.strip().endswith("</html>")


def test_web_ui_covers_every_workflow(api):
    html = WEBUI_HTML
    # Every studio operation the page drives must be wired to an endpoint.
    for endpoint in (
        "/v1/analyze",
        "/v1/voices",
        "/v1/speak",
        "/v1/clone",
        "/v1/verify",
        "/v1/dialogue",
        "/v1/narrate",
    ):
        assert endpoint in html
    # Every control the page promises must exist in the markup.
    for element_id in (
        "voices",
        "selected-voice",
        "analyze-file",
        "analyze-name",
        "analyze-denoise",
        "analyze-btn",
        "save-voice-btn",
        "speak-text",
        "speak-style",
        "speak-seed",
        "speak-ssml",
        "speak-lexicon",
        "speak-btn",
        "speak-audio",
        "clone-file",
        "clone-btn",
        "clone-audio",
        "verify-file",
        "verify-btn",
        "dialogue-script",
        "dialogue-gap",
        "dialogue-crossfade",
        "dialogue-btn",
        "dialogue-audio",
        "narration-document",
        "narration-voice",
        "narration-chapter-gap",
        "narration-paragraph-gap",
        "narration-srt",
        "narration-btn",
        "narration-audio",
        "narration-srt-download",
    ):
        assert f'id="{element_id}"' in html
    # All four audio effects are offered as checkboxes.
    for effect in ("echo", "reverb", "fade", "loudness"):
        assert f'class="speak-effect" type="checkbox" value="{effect}"' in html
    # All six speaking styles are offered in the style picker.
    for style in ("neutral", "happy", "excited", "sad", "angry", "calm"):
        assert f'value="{style}"' in html
    # The speak form sends the SSML checkbox to POST /v1/speak.
    assert 'ssml: $("speak-ssml").checked' in html
    # The speak form sends the lexicon field and the ticked effects.
    assert "lexicon: lexiconRaw ? lexicon : undefined" in html
    assert "effects: effects" in html
    assert 'document.querySelectorAll(".speak-effect:checked")' in html
    # The dialogue form posts its script, gap and crossfade to POST /v1/dialogue.
    assert 'apiCall("/v1/dialogue"' in html
    assert "gap_s: gap" in html
    assert "crossfade_ms: crossfade" in html
    # The narration form posts its document, gaps and SRT flag to POST /v1/narrate.
    assert 'apiCall("/v1/narrate"' in html
    assert "chapter_gap_s: chapterGap" in html
    assert "paragraph_gap_s: paragraphGap" in html
    assert 'srt: $("narration-srt").checked' in html


def test_web_ui_has_no_external_dependencies():
    # The page must work offline: no CDN, no external scripts or links.
    assert "http://" not in WEBUI_HTML
    assert "https://" not in WEBUI_HTML
    assert "<script src=" not in WEBUI_HTML
    assert "<link " not in WEBUI_HTML


def test_web_ui_post_to_root_is_404(api):
    assert _call(api, "POST", "/").status == 404


def test_health_still_returns_json(api):
    response = _call(api, "GET", "/health")
    assert response.status == 200
    assert response.content_type == "application/json"
    assert response.raw_body is None
    assert response.payload["status"] == "ok"
