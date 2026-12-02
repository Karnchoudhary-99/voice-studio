"""Unit tests for the HTTP API — pure handler, no socket binding."""

import base64
import json

import numpy as np
import pytest

from voice_studio.analyze import analyze_reference
from voice_studio.api import MAX_BODY_BYTES, ApiError, Request, Response, VoiceStudioApi
from voice_studio.audio import TARGET_SAMPLE_RATE, write_wav, write_wav_bytes
from voice_studio.library import VoiceLibrary
from voice_studio.synth import SPEAKER_A, SPEAKER_B, synthesize_utterance

SR = TARGET_SAMPLE_RATE


def _utterance(spec, seed, duration_s=3.0):
    return synthesize_utterance(spec, duration_s=duration_s, seed=seed, sample_rate=SR)


def _wav_b64(samples):
    return base64.b64encode(write_wav_bytes(samples, SR)).decode("ascii")


def _profile_dict(tmp_path, spec, seed, name):
    path = tmp_path / f"{name}.wav"
    write_wav(str(path), _utterance(spec, seed), SR)
    return analyze_reference(str(path), name=name).profile.to_dict()


@pytest.fixture
def api(tmp_path):
    return VoiceStudioApi(VoiceLibrary(tmp_path / "library"))


@pytest.fixture
def alice(tmp_path):
    return _profile_dict(tmp_path, SPEAKER_A, seed=1, name="alice")


def _call(api, method, path, body=None):
    raw = b"" if body is None else json.dumps(body).encode("utf-8")
    return api.handle(Request(method=method, path=path, body=raw))


def test_health_reports_version(api):
    response = _call(api, "GET", "/health")
    assert response.status == 200
    assert response.payload["status"] == "ok"
    assert response.payload["version"]


def test_unknown_route_is_404(api):
    assert _call(api, "GET", "/nope").status == 404


def test_malformed_json_is_400(api):
    response = api.handle(Request(method="POST", path="/v1/analyze", body=b"{not json"))
    assert response.status == 400
    assert "error" in response.payload


def test_non_object_json_is_400(api):
    response = api.handle(Request(method="POST", path="/v1/analyze", body=b"[1, 2]"))
    assert response.status == 400


def test_list_voices_empty(api):
    response = _call(api, "GET", "/v1/voices")
    assert response.status == 200
    assert response.payload == {"voices": []}


def test_analyze_returns_profile(api):
    samples = _utterance(SPEAKER_A, seed=1)
    response = _call(api, "POST", "/v1/analyze", {"wav_base64": _wav_b64(samples), "name": "alice"})
    assert response.status == 200
    profile = response.payload["profile"]
    assert profile["name"] == "alice"
    assert profile["mean_f0"] == pytest.approx(SPEAKER_A.base_f0, rel=0.25)
    assert response.payload["n_frames"] > 100
    assert response.payload["quality"]["verdict"] == "excellent"


def test_analyze_returns_quality_for_noisy_upload(api):
    rng = np.random.default_rng(0)
    clean = _utterance(SPEAKER_A, seed=1)
    noisy = clean + rng.normal(0, 0.12, len(clean)).astype(np.float32)
    response = _call(api, "POST", "/v1/analyze", {"wav_base64": _wav_b64(noisy), "name": "alice"})
    assert response.status == 200
    assert response.payload["quality"]["verdict"] == "usable"
    assert any("nois" in issue for issue in response.payload["quality"]["issues"])


def test_analyze_rejects_bad_base64(api):
    response = _call(api, "POST", "/v1/analyze", {"wav_base64": "!!!not-base64!!!"})
    assert response.status == 400


def test_analyze_rejects_non_wav(api):
    encoded = base64.b64encode(b"not a wav").decode("ascii")
    response = _call(api, "POST", "/v1/analyze", {"wav_base64": encoded})
    assert response.status == 400


def test_analyze_rejects_missing_wav(api):
    assert _call(api, "POST", "/v1/analyze", {}).status == 400


def test_compare_same_vs_different_voices(api):
    a1 = _wav_b64(_utterance(SPEAKER_A, seed=1))
    a2 = _wav_b64(_utterance(SPEAKER_A, seed=2))
    b1 = _wav_b64(_utterance(SPEAKER_B, seed=1))
    same = _call(api, "POST", "/v1/compare", {"wav_a_base64": a1, "wav_b_base64": a2})
    diff = _call(api, "POST", "/v1/compare", {"wav_a_base64": a1, "wav_b_base64": b1})
    assert same.status == 200 and diff.status == 200
    assert same.payload["similarity"] > diff.payload["similarity"]
    assert "same voice" in same.payload["verdict"]


def test_clone_with_inline_profile(api, tmp_path, alice):
    base = _utterance(SPEAKER_B, seed=5)
    response = _call(api, "POST", "/v1/clone", {"profile": alice, "wav_base64": _wav_b64(base)})
    assert response.status == 200
    payload = response.payload
    assert payload["target_f0"] == pytest.approx(alice["mean_f0"], rel=0.05)
    assert payload["similarity"] > 0.7
    assert payload["duration_s"] > 0
    decoded = base64.b64decode(payload["wav_base64"])
    assert decoded[:4] == b"RIFF"


def test_clone_with_library_voice(api, tmp_path, alice):
    added = _call(api, "POST", "/v1/voices", {"profile": alice, "tags": ["demo"]})
    assert added.status == 201
    base = _utterance(SPEAKER_B, seed=5)
    response = _call(api, "POST", "/v1/clone", {"voice": "alice", "wav_base64": _wav_b64(base)})
    assert response.status == 200
    assert response.payload["similarity"] > 0.7


def test_clone_unknown_voice_is_404(api):
    base = _utterance(SPEAKER_B, seed=5)
    response = _call(api, "POST", "/v1/clone", {"voice": "ghost", "wav_base64": _wav_b64(base)})
    assert response.status == 404


def test_clone_voice_and_profile_together_is_400(api, alice):
    base = _utterance(SPEAKER_B, seed=5)
    response = _call(
        api,
        "POST",
        "/v1/clone",
        {"voice": "alice", "profile": alice, "wav_base64": _wav_b64(base)},
    )
    assert response.status == 400


def test_speak_returns_audio(api, alice):
    response = _call(api, "POST", "/v1/speak", {"profile": alice, "text": "Hello from Mars."})
    assert response.status == 200
    payload = response.payload
    assert payload["n_words"] == 3
    assert payload["duration_s"] > 0
    assert payload["similarity"] > 0.7
    assert base64.b64decode(payload["wav_base64"])[:4] == b"RIFF"


def test_speak_empty_text_is_400(api, alice):
    response = _call(api, "POST", "/v1/speak", {"profile": alice, "text": "   "})
    assert response.status == 400


def test_speak_non_integer_seed_is_400(api, alice):
    response = _call(api, "POST", "/v1/speak", {"profile": alice, "text": "Hi.", "seed": "zero"})
    assert response.status == 400


def test_evaluate_scores_audio(api, tmp_path, alice):
    clip = _utterance(SPEAKER_A, seed=3)
    response = _call(api, "POST", "/v1/evaluate", {"profile": alice, "wav_base64": _wav_b64(clip)})
    assert response.status == 200
    payload = response.payload
    assert payload["similarity"] > 0.8
    assert payload["passed"] is True
    assert payload["verdict"] in ("excellent", "good", "fair", "poor")


def test_voice_crud_round_trip(api, alice):
    added = _call(api, "POST", "/v1/voices", {"profile": alice, "tags": ["demo"]})
    assert added.status == 201
    assert added.payload["voice"]["profile"]["name"] == "alice"

    duplicate = _call(api, "POST", "/v1/voices", {"profile": alice})
    assert duplicate.status == 409

    listed = _call(api, "GET", "/v1/voices")
    assert [voice["name"] for voice in listed.payload["voices"]] == ["alice"]
    assert listed.payload["voices"][0]["tags"] == ["demo"]

    got = _call(api, "GET", "/v1/voices/alice")
    assert got.status == 200
    assert got.payload["voice"]["profile"]["mean_f0"] == pytest.approx(alice["mean_f0"])

    deleted = _call(api, "DELETE", "/v1/voices/alice")
    assert deleted.status == 200
    assert _call(api, "GET", "/v1/voices/alice").status == 404
    assert _call(api, "DELETE", "/v1/voices/alice").status == 404


def test_get_unknown_voice_is_404(api):
    assert _call(api, "GET", "/v1/voices/ghost").status == 404


def test_add_voice_rejects_bad_profile(api):
    response = _call(api, "POST", "/v1/voices", {"profile": {"name": "x"}})
    assert response.status == 400


def test_request_json_body_empty_is_400():
    request = Request(method="POST", path="/v1/analyze", body=b"")
    with pytest.raises(ApiError):
        request.json_body()


def test_response_shape():
    response = Response(200, {"ok": True})
    assert response.status == 200
    assert response.payload == {"ok": True}
    assert MAX_BODY_BYTES == 64 * 1024 * 1024


def test_numpy_types_do_not_leak_into_json(api, alice):
    # Every payload must survive json.dumps — numpy scalars would not.
    clip = _utterance(SPEAKER_A, seed=3)
    base = _utterance(SPEAKER_B, seed=5)
    for method, path, body in [
        ("GET", "/health", None),
        ("POST", "/v1/analyze", {"wav_base64": _wav_b64(clip)}),
        ("POST", "/v1/compare", {"wav_a_base64": _wav_b64(clip), "wav_b_base64": _wav_b64(clip)}),
        ("POST", "/v1/clone", {"profile": alice, "wav_base64": _wav_b64(base)}),
        ("POST", "/v1/speak", {"profile": alice, "text": "Hello."}),
        ("POST", "/v1/evaluate", {"profile": alice, "wav_base64": _wav_b64(clip)}),
    ]:
        response = _call(api, method, path, body)
        assert response.status == 200, (method, path, response.payload)
        json.dumps(response.payload)


def test_verify_accepts_genuine_clip(api, alice):
    clip = _utterance(SPEAKER_A, seed=3)
    response = _call(api, "POST", "/v1/verify", {"profile": alice, "wav_base64": _wav_b64(clip)})
    assert response.status == 200
    payload = response.payload
    assert payload["accepted"] is True
    assert payload["similarity"] > 0.9
    assert payload["threshold"] == pytest.approx(0.85)
    assert payload["margin"] > 0
    assert payload["voice"] == "alice"
    assert "accepted" in payload["summary"]


def test_verify_rejects_impostor_clip(api, alice):
    clip = _utterance(SPEAKER_B, seed=3)
    response = _call(api, "POST", "/v1/verify", {"profile": alice, "wav_base64": _wav_b64(clip)})
    assert response.status == 200
    assert response.payload["accepted"] is False
    assert response.payload["similarity"] < 0.8
    assert response.payload["margin"] < 0


def test_verify_threshold_override(api, alice):
    clip = _utterance(SPEAKER_B, seed=3)
    response = _call(
        api,
        "POST",
        "/v1/verify",
        {"profile": alice, "wav_base64": _wav_b64(clip), "threshold": 0.5},
    )
    assert response.status == 200
    assert response.payload["accepted"] is True
    assert response.payload["threshold"] == pytest.approx(0.5)


def test_verify_by_library_voice(api, alice):
    assert _call(api, "POST", "/v1/voices", {"profile": alice}).status == 201
    clip = _utterance(SPEAKER_A, seed=3)
    response = _call(api, "POST", "/v1/verify", {"voice": "alice", "wav_base64": _wav_b64(clip)})
    assert response.status == 200
    assert response.payload["accepted"] is True


def test_verify_errors(api, alice):
    clip = _utterance(SPEAKER_A, seed=3)
    # No voice and no profile.
    assert _call(api, "POST", "/v1/verify", {"wav_base64": _wav_b64(clip)}).status == 400
    # No WAV.
    assert _call(api, "POST", "/v1/verify", {"profile": alice}).status == 400
    # Unknown library voice.
    assert (
        _call(api, "POST", "/v1/verify", {"voice": "ghost", "wav_base64": _wav_b64(clip)}).status
        == 404
    )
    # Non-numeric threshold.
    response = _call(
        api,
        "POST",
        "/v1/verify",
        {"profile": alice, "wav_base64": _wav_b64(clip), "threshold": "high"},
    )
    assert response.status == 400


def test_speak_style_changes_delivery(api, alice):
    plain = _call(api, "POST", "/v1/speak", {"profile": alice, "text": "Hello from Mars."})
    happy = _call(
        api, "POST", "/v1/speak", {"profile": alice, "text": "Hello from Mars.", "style": "happy"}
    )
    assert plain.status == 200 and happy.status == 200
    assert plain.payload["style"] == "neutral"
    assert happy.payload["style"] == "happy"
    assert happy.payload["mean_f0"] > plain.payload["mean_f0"]
    assert happy.payload["duration_s"] < plain.payload["duration_s"]
    assert happy.payload["similarity"] > 0.7


def test_speak_unknown_style_is_400(api, alice):
    response = _call(
        api, "POST", "/v1/speak", {"profile": alice, "text": "Hi.", "style": "robotic"}
    )
    assert response.status == 400
    assert "unknown speaking style" in response.payload["error"]


def test_speak_non_string_style_is_400(api, alice):
    response = _call(api, "POST", "/v1/speak", {"profile": alice, "text": "Hi.", "style": 3})
    assert response.status == 400


def _ramp_utterance(f0_start, f0_end, duration_s=2.5):
    """Harmonic-stack utterance whose pitch ramps linearly (phase-continuous)."""
    from voice_studio.synth import N_HARMONICS, formant_weight

    n = int(duration_s * SR)
    f0 = np.linspace(f0_start, f0_end, n)
    phase = 2 * np.pi * np.cumsum(f0) / SR
    harmonics = np.arange(1, N_HARMONICS + 1, dtype=np.float64)
    weights = (
        formant_weight(harmonics * ((f0_start + f0_end) / 2.0), SPEAKER_B.formants) / harmonics
    )
    signal = sum(w * np.sin(h * phase) for h, w in zip(harmonics, weights))
    peak = float(np.max(np.abs(signal)))
    return (signal * (0.8 / peak)).astype(np.float32)


def _half_mean_f0(samples):
    from voice_studio.audio import frame_signal
    from voice_studio.features import pitch_track

    frames = frame_signal(samples, SR, frame_ms=50.0, hop_ms=10.0)
    f0s = pitch_track(frames, SR)
    half = len(f0s) // 2
    first = f0s[:half][f0s[:half] > 0]
    second = f0s[half:][f0s[half:] > 0]
    return float(np.mean(first)), float(np.mean(second))


def test_speak_prosody_borrows_contour(api, alice):
    from voice_studio.audio import load_wav_bytes

    source = _ramp_utterance(150, 300)
    response = _call(
        api,
        "POST",
        "/v1/speak",
        {
            "profile": alice,
            "text": "Hello world this is a test sentence for prosody.",
            "prosody": _wav_b64(source),
        },
    )
    assert response.status == 200
    assert response.payload["prosody"] is True
    samples, _ = load_wav_bytes(base64.b64decode(response.payload["wav_base64"]))
    first, second = _half_mean_f0(samples)
    assert second >= 1.08 * first
    assert response.payload["similarity"] > 0.7


def test_speak_without_prosody_flag_is_false(api, alice):
    response = _call(api, "POST", "/v1/speak", {"profile": alice, "text": "Hi."})
    assert response.status == 200
    assert response.payload["prosody"] is False


def test_speak_prosody_invalid_base64_is_400(api, alice):
    response = _call(
        api, "POST", "/v1/speak", {"profile": alice, "text": "Hi.", "prosody": "not-base64!!"}
    )
    assert response.status == 400


def test_speak_ssml_break_lengthens_audio(api, alice):
    plain = _call(api, "POST", "/v1/speak", {"profile": alice, "text": "Wait for it. Now go."})
    marked = _call(
        api,
        "POST",
        "/v1/speak",
        {"profile": alice, "text": 'Wait for it. <break time="1s"/> Now go.', "ssml": True},
    )
    assert plain.status == 200 and marked.status == 200
    assert marked.payload["ssml"] is True
    assert plain.payload["ssml"] is False
    assert marked.payload["duration_s"] > plain.payload["duration_s"] + 0.8
    assert marked.payload["similarity"] > 0.7


def test_speak_ssml_bad_markup_is_400(api, alice):
    response = _call(
        api,
        "POST",
        "/v1/speak",
        {"profile": alice, "text": "<emphasis>oops</prosody>", "ssml": True},
    )
    assert response.status == 400
    assert "mismatched closing tag" in response.payload["error"]


def test_speak_ssml_non_boolean_is_400(api, alice):
    response = _call(api, "POST", "/v1/speak", {"profile": alice, "text": "Hi.", "ssml": "yes"})
    assert response.status == 400


def test_speak_ssml_and_prosody_together_is_400(api, alice):
    response = _call(
        api,
        "POST",
        "/v1/speak",
        {
            "profile": alice,
            "text": "Hi.",
            "ssml": True,
            "prosody": _wav_b64(_utterance(SPEAKER_B, seed=2)),
        },
    )
    assert response.status == 400
    assert "cannot be combined" in response.payload["error"]


def test_speak_lexicon_substitutes_spelling(api, alice):
    response = _call(
        api,
        "POST",
        "/v1/speak",
        {"profile": alice, "text": "I know SQL.", "lexicon": {"SQL": "sequel"}},
    )
    assert response.status == 200
    assert response.payload["text"] == "i know sequel."
    assert response.payload["lexicon_entries"] == 1


def test_speak_bad_lexicon_is_400(api, alice):
    response = _call(
        api, "POST", "/v1/speak", {"profile": alice, "text": "Hi.", "lexicon": {"sql": "123"}}
    )
    assert response.status == 400
    response = _call(
        api, "POST", "/v1/speak", {"profile": alice, "text": "Hi.", "lexicon": "sequel"}
    )
    assert response.status == 400


def test_speak_effects_lengthen_audio(api, alice):
    plain = _call(api, "POST", "/v1/speak", {"profile": alice, "text": "Hello Mars."})
    assert plain.status == 200
    echoed = _call(
        api, "POST", "/v1/speak", {"profile": alice, "text": "Hello Mars.", "effects": ["echo"]}
    )
    assert echoed.status == 200
    assert echoed.payload["effects"] == ["echo"]
    assert echoed.payload["duration_s"] > plain.payload["duration_s"]


def test_speak_bad_effect_is_400(api, alice):
    response = _call(
        api, "POST", "/v1/speak", {"profile": alice, "text": "Hi.", "effects": ["flanger"]}
    )
    assert response.status == 400
    response = _call(api, "POST", "/v1/speak", {"profile": alice, "text": "Hi.", "effects": "echo"})
    assert response.status == 400


def test_speak_prosody_plus_effects_is_400(api, alice):
    base = _utterance(SPEAKER_B, seed=2)
    response = _call(
        api,
        "POST",
        "/v1/speak",
        {"profile": alice, "text": "Hi.", "prosody": _wav_b64(base), "effects": ["echo"]},
    )
    assert response.status == 400


# --- Dialogue --------------------------------------------------------------


def _add_library_voice(api, tmp_path, spec, seed, name):
    profile = _profile_dict(tmp_path, spec, seed, name)
    response = _call(api, "POST", "/v1/voices", {"profile": profile})
    assert response.status == 201
    return profile


def test_dialogue_renders_two_voices(api, tmp_path):
    _add_library_voice(api, tmp_path, SPEAKER_A, 1, "alice")
    _add_library_voice(api, tmp_path, SPEAKER_B, 1, "bob")
    response = _call(
        api,
        "POST",
        "/v1/dialogue",
        {"script": "[alice] Hello, Bob.\n[bob:excited] Hi, Alice!"},
    )
    assert response.status == 200
    payload = response.payload
    assert payload["n_lines"] == 2
    assert payload["n_words"] >= 4
    assert payload["lines"][0]["voice"] == "alice"
    assert payload["lines"][1]["voice"] == "bob"
    assert payload["lines"][1]["style"] == "excited"
    # Alice (~112 Hz) vs Bob (~190 Hz): each turn used its own voice.
    assert payload["lines"][0]["mean_f0"] < 150
    assert payload["lines"][1]["mean_f0"] > 160
    assert payload["mean_similarity"] > 0.8
    decoded = base64.b64decode(payload["wav_base64"])
    assert len(decoded) > 1000


def test_dialogue_crossfade_shortens(api, tmp_path):
    _add_library_voice(api, tmp_path, SPEAKER_A, 1, "alice")
    _add_library_voice(api, tmp_path, SPEAKER_B, 1, "bob")
    script = "[alice] Hello there.\n[bob] Hi Alice."
    gapped = _call(api, "POST", "/v1/dialogue", {"script": script, "gap_s": 0.5})
    faded = _call(api, "POST", "/v1/dialogue", {"script": script, "crossfade_ms": 200})
    assert gapped.status == 200 and faded.status == 200
    assert faded.payload["duration_s"] < gapped.payload["duration_s"]


def test_dialogue_unknown_voice_is_400(api, tmp_path):
    _add_library_voice(api, tmp_path, SPEAKER_A, 1, "alice")
    response = _call(api, "POST", "/v1/dialogue", {"script": "[carol] Hello."})
    assert response.status == 400
    assert "carol" in response.payload["error"]


def test_dialogue_empty_script_is_400(api):
    assert _call(api, "POST", "/v1/dialogue", {"script": "  "}).status == 400
    assert _call(api, "POST", "/v1/dialogue", {}).status == 400


def test_dialogue_bad_options_are_400(api, tmp_path):
    _add_library_voice(api, tmp_path, SPEAKER_A, 1, "alice")
    script = "[alice] Hello."
    assert _call(api, "POST", "/v1/dialogue", {"script": script, "gap_s": -1}).status == 400
    assert (
        _call(api, "POST", "/v1/dialogue", {"script": script, "crossfade_ms": "fast"}).status == 400
    )
    assert _call(api, "POST", "/v1/dialogue", {"script": script, "seed": 1.5}).status == 400


# --- Narration -------------------------------------------------------------


NARRATION_DOCUMENT = """\
# Mars Log
@voice alice
@style calm

## Chapter One: Arrival
The dome lights came on at dawn. Nobody had slept.

## Chapter Two: The Storm
@voice bob
@style excited
Dust rolled over the ridge like a red tide.
"""


def test_narrate_renders_two_voices(api, tmp_path):
    _add_library_voice(api, tmp_path, SPEAKER_A, 1, "alice")
    _add_library_voice(api, tmp_path, SPEAKER_B, 1, "bob")
    response = _call(api, "POST", "/v1/narrate", {"document": NARRATION_DOCUMENT})
    assert response.status == 200
    payload = response.payload
    assert payload["title"] == "Mars Log"
    assert payload["n_chapters"] == 2
    assert payload["n_words"] == 19
    assert payload["chapters"][0]["voice"] == "alice"
    assert payload["chapters"][0]["style"] == "calm"
    assert payload["chapters"][1]["voice"] == "bob"
    assert payload["chapters"][1]["style"] == "excited"
    # Alice (~112 Hz) vs Bob (~190 Hz): each chapter used its own voice.
    assert payload["chapters"][0]["mean_f0"] < 150
    assert payload["chapters"][1]["mean_f0"] > 160
    assert payload["mean_similarity"] > 0.8
    assert payload["srt"] is None  # srt defaults to off
    decoded = base64.b64decode(payload["wav_base64"])
    assert len(decoded) > 1000


def test_narrate_with_srt_returns_captions(api, tmp_path):
    _add_library_voice(api, tmp_path, SPEAKER_A, 1, "alice")
    response = _call(
        api,
        "POST",
        "/v1/narrate",
        {"document": "## Only\n@voice alice\nThe dome lights came on.", "srt": True},
    )
    assert response.status == 200
    srt = response.payload["srt"]
    assert srt is not None
    assert "00:00:00,000 -->" in srt
    assert "the dome lights came on" in srt


def test_narrate_default_voice_covers_voiceless_chapters(api, tmp_path):
    _add_library_voice(api, tmp_path, SPEAKER_A, 1, "alice")
    response = _call(
        api,
        "POST",
        "/v1/narrate",
        {
            "document": "## No Directive\nThe dome lights came on.",
            "default_voice": "alice",
        },
    )
    assert response.status == 200
    assert response.payload["chapters"][0]["voice"] == "alice"


def test_narrate_unknown_voice_is_400(api, tmp_path):
    _add_library_voice(api, tmp_path, SPEAKER_A, 1, "alice")
    response = _call(
        api,
        "POST",
        "/v1/narrate",
        {"document": "## Only\n@voice carol\nHello there."},
    )
    assert response.status == 400
    assert "carol" in response.payload["error"]


def test_narrate_empty_document_is_400(api):
    assert _call(api, "POST", "/v1/narrate", {"document": "  "}).status == 400
    assert _call(api, "POST", "/v1/narrate", {}).status == 400


def test_narrate_bad_options_are_400(api, tmp_path):
    _add_library_voice(api, tmp_path, SPEAKER_A, 1, "alice")
    document = "## Only\n@voice alice\nHello."
    assert (
        _call(api, "POST", "/v1/narrate", {"document": document, "chapter_gap_s": -1}).status == 400
    )
    assert (
        _call(api, "POST", "/v1/narrate", {"document": document, "paragraph_gap_s": "wide"}).status
        == 400
    )
    assert _call(api, "POST", "/v1/narrate", {"document": document, "seed": 1.5}).status == 400
    assert _call(api, "POST", "/v1/narrate", {"document": document, "srt": "yes"}).status == 400


def _add_voice(api, tmp_path, spec, seed, name):
    profile = _profile_dict(tmp_path, spec, seed, name)
    response = _call(api, "POST", "/v1/voices", {"profile": profile})
    assert response.status == 201, response.payload
    return profile


def test_matrix_empty_library(api):
    response = _call(api, "GET", "/v1/voices/matrix")
    assert response.status == 200
    assert response.payload["voices"] == []
    assert response.payload["clusters"] == []
    assert response.payload["mean_similarity"] == 0.0


def test_matrix_compares_library_voices(api, tmp_path):
    _add_voice(api, tmp_path, SPEAKER_A, 1, "alice")
    _add_voice(api, tmp_path, SPEAKER_A, 5, "alice-twin")
    _add_voice(api, tmp_path, SPEAKER_B, 1, "bob")
    response = _call(api, "GET", "/v1/voices/matrix")
    assert response.status == 200
    payload = response.payload
    assert payload["voices"] == ["alice", "alice-twin", "bob"]
    assert payload["matrix"]["alice"]["alice-twin"] > 0.9
    assert payload["matrix"]["alice"]["bob"] < 0.8
    assert payload["clusters"] == [["alice", "alice-twin"]]
    assert payload["nearest_neighbours"]["alice"][0][0] == "alice-twin"


def test_matrix_threshold_query_param(api, tmp_path):
    _add_voice(api, tmp_path, SPEAKER_A, 1, "alice")
    _add_voice(api, tmp_path, SPEAKER_A, 5, "alice-twin")
    response = api.handle(
        Request(method="GET", path="/v1/voices/matrix", query={"threshold": "0.999"})
    )
    assert response.status == 200
    assert response.payload["clusters"] == []
    assert response.payload["threshold"] == 0.999


def test_matrix_bad_threshold_is_400(api):
    response = api.handle(
        Request(method="GET", path="/v1/voices/matrix", query={"threshold": "2.0"})
    )
    assert response.status == 400
    assert "threshold" in response.payload["error"]
    response = api.handle(
        Request(method="GET", path="/v1/voices/matrix", query={"threshold": "abc"})
    )
    assert response.status == 400


def test_matrix_route_beats_voice_name_route(api):
    # "matrix" must not be read as a voice name by /v1/voices/<name>.
    response = _call(api, "GET", "/v1/voices/matrix")
    assert response.status == 200
    assert "voices" in response.payload
    assert _call(api, "GET", "/v1/voices/matrix").status == 200
    assert _call(api, "GET", "/v1/voices/nobody").status == 404
