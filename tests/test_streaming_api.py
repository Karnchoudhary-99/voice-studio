"""Tests for streaming synthesis over HTTP (api.py stream + server.py chunked)."""

import base64
import json

import pytest

from voice_studio.analyze import analyze_reference
from voice_studio.api import Request, VoiceStudioApi
from voice_studio.audio import TARGET_SAMPLE_RATE, load_wav_bytes, write_wav
from voice_studio.library import VoiceLibrary
from voice_studio.server import encode_chunked
from voice_studio.synth import SPEAKER_A, SPEAKER_B, synthesize_utterance

SR = TARGET_SAMPLE_RATE


def _wav_b64(samples):
    from voice_studio.audio import write_wav_bytes

    return base64.b64encode(write_wav_bytes(samples, SR)).decode("ascii")


@pytest.fixture
def api(tmp_path):
    library = VoiceLibrary(tmp_path / "library")
    for spec, seed, name in [(SPEAKER_A, 1, "Alice"), (SPEAKER_B, 1, "Bob")]:
        path = tmp_path / f"{name.lower()}.wav"
        write_wav(
            str(path),
            synthesize_utterance(spec, duration_s=3.0, seed=seed, sample_rate=SR),
            SR,
        )
        library.add(analyze_reference(str(path), name=name).profile)
    return VoiceStudioApi(library)


def _call(api, method, path, body=None):
    raw = b"" if body is None else json.dumps(body).encode("utf-8")
    return api.handle(Request(method=method, path=path, body=raw))


def _read_stream(response):
    """Consume a streaming response into parsed NDJSON events."""
    assert response.stream is not None
    lines = b"".join(response.stream).decode("utf-8").strip().split("\n")
    return [json.loads(line) for line in lines]


class TestEncodeChunked:
    def test_frames_each_chunk(self):
        assert encode_chunked([b"hello", b"world"]) == (
            b"5\r\nhello\r\n5\r\nworld\r\n0\r\n\r\n"
        )

    def test_hex_sizes(self):
        assert encode_chunked([b"x" * 255]) == b"ff\r\n" + b"x" * 255 + b"\r\n0\r\n\r\n"

    def test_empty_chunks_skipped(self):
        assert encode_chunked([b"a", b"", b"b"]) == b"1\r\na\r\n1\r\nb\r\n0\r\n\r\n"

    def test_no_chunks_is_just_terminator(self):
        assert encode_chunked([]) == b"0\r\n\r\n"

    def test_lazy_generator(self):
        seen: list[int] = []

        def gen():
            for index in range(3):
                seen.append(index)
                yield f"chunk{index}".encode()

        body = encode_chunked(gen())
        assert seen == [0, 1, 2]
        assert body.count(b"\r\n") == 8  # 3 frames * 2 + terminator's 2


class TestSpeakStream:
    def test_streams_chunks_then_done(self, api):
        text = (
            "Hello Mars, welcome to the red planet where the dust storms rage "
            "for weeks on end and the rovers hide. Good evening from the dome, "
            "the lights are on and the crowd is roaring for the home team tonight. "
            "Stay tuned for the final round of the championship under the "
            "floodlights of Olympus Mons."
        )
        response = _call(api, "POST", "/v1/speak/stream", {"voice": "Alice", "text": text})
        assert response.status == 200
        assert response.content_type == "application/x-ndjson"
        events = _read_stream(response)
        chunks = [e for e in events if e["event"] == "chunk"]
        done = [e for e in events if e["event"] == "done"]
        # 295 chars of sentences pack into two chunks (240-char cap).
        assert len(chunks) == 2
        assert [c["index"] for c in chunks] == [0, 1]
        assert chunks[0]["text"].startswith("hello mars")
        assert chunks[1]["text"].endswith("olympus mons.")
        assert chunks[0]["sample_rate"] == SR
        assert chunks[0]["similarity"] > 0.8
        # Each chunk's audio decodes to real WAV samples.
        samples, rate = load_wav_bytes(base64.b64decode(chunks[0]["wav_base64"]))
        assert rate == SR
        assert len(samples) > 0
        assert len(done) == 1
        assert done[0]["chunks"] == 2
        assert done[0]["duration_s"] == pytest.approx(
            chunks[0]["duration_s"] + chunks[1]["duration_s"], abs=0.01
        )

    def test_stream_is_lazy(self, api):
        # The response carries a generator, not a rendered body: the
        # first chunk is available before the rest is consumed.
        response = _call(api, "POST", "/v1/speak/stream", {"voice": "Alice", "text": "Hi."})
        assert response.status == 200
        first = next(response.stream)
        assert json.loads(first)["event"] == "chunk"

    def test_stream_rejects_bad_requests(self, api):
        assert _call(api, "POST", "/v1/speak/stream", {"voice": "Alice"}).status == 400
        assert _call(
            api, "POST", "/v1/speak/stream", {"voice": "Alice", "text": "   "}
        ).status == 400
        assert _call(
            api, "POST", "/v1/speak/stream", {"voice": "Alice", "text": "###"}
        ).status == 400
        assert _call(
            api, "POST", "/v1/speak/stream", {"voice": "Alice", "text": "Hi.", "seed": "x"}
        ).status == 400
        assert _call(
            api, "POST", "/v1/speak/stream", {"voice": "Nobody", "text": "Hi."}
        ).status in (400, 404)

    def test_stream_rejects_ssml_and_effects(self, api):
        assert (
            _call(
                api,
                "POST",
                "/v1/speak/stream",
                {"voice": "Alice", "text": "Hi.", "ssml": True},
            ).status
            == 400
        )
        assert (
            _call(
                api,
                "POST",
                "/v1/speak/stream",
                {"voice": "Alice", "text": "Hi.", "effects": ["echo"]},
            ).status
            == 400
        )

    def test_stream_honors_style_and_seed(self, api):
        first = _read_stream(
            _call(
                api,
                "POST",
                "/v1/speak/stream",
                {"voice": "Alice", "text": "Hello.", "style": "happy", "seed": 7},
            )
        )
        second = _read_stream(
            _call(
                api,
                "POST",
                "/v1/speak/stream",
                {"voice": "Alice", "text": "Hello.", "style": "happy", "seed": 7},
            )
        )
        assert first == second  # deterministic for a fixed seed
        plain = _read_stream(
            _call(api, "POST", "/v1/speak/stream", {"voice": "Alice", "text": "Hello."})
        )
        assert first[0]["wav_base64"] != plain[0]["wav_base64"]


class TestIdentifyEndpoint:
    def test_identifies_alice_clip(self, api):
        clip = _wav_b64(synthesize_utterance(SPEAKER_A, duration_s=3.0, seed=2, sample_rate=SR))
        response = _call(api, "POST", "/v1/identify", {"wav_base64": clip})
        assert response.status == 200
        body = response.payload
        assert body["identified"] is True
        assert body["best"]["voice"] == "Alice"
        assert body["best"]["similarity"] > 0.9
        assert [r["voice"] for r in body["ranked"]] == ["Alice", "Bob"]

    def test_unknown_speaker_below_threshold(self, api):
        clip = _wav_b64(synthesize_utterance(SPEAKER_A, duration_s=3.0, seed=2, sample_rate=SR))
        response = _call(
            api, "POST", "/v1/identify", {"wav_base64": clip, "threshold": 0.999}
        )
        assert response.status == 200
        assert response.payload["identified"] is False
        assert response.payload["best"]["voice"] == "Alice"

    def test_top_n_caps_ranking(self, api):
        clip = _wav_b64(synthesize_utterance(SPEAKER_A, duration_s=3.0, seed=2, sample_rate=SR))
        response = _call(api, "POST", "/v1/identify", {"wav_base64": clip, "top_n": 1})
        assert len(response.payload["ranked"]) == 1

    def test_rejects_bad_requests(self, api):
        assert _call(api, "POST", "/v1/identify", {}).status == 400
        clip = _wav_b64(synthesize_utterance(SPEAKER_A, duration_s=3.0, seed=2, sample_rate=SR))
        assert (
            _call(api, "POST", "/v1/identify", {"wav_base64": clip, "threshold": 1.5}).status
            == 400
        )
        assert (
            _call(api, "POST", "/v1/identify", {"wav_base64": clip, "top_n": 0}).status
            == 400
        )


class TestStreamingAuthAndLimits:
    def test_locked_api_rejects_stream_and_identify_without_token(self, tmp_path):
        from voice_studio.api import Request, VoiceStudioApi
        from voice_studio.library import VoiceLibrary

        locked = VoiceStudioApi(VoiceLibrary(tmp_path / "library"), token="secret-token")
        stream = locked.handle(
            Request(
                method="POST",
                path="/v1/speak/stream",
                body=json.dumps({"voice": "Alice", "text": "Hi."}).encode(),
            )
        )
        assert stream.status == 401
        assert stream.stream is None  # no audio leaks past auth
        identify = locked.handle(Request(method="POST", path="/v1/identify", body=b"{}"))
        assert identify.status == 401

    def test_rate_limit_applies_to_stream(self, tmp_path):
        from voice_studio.api import Request, VoiceStudioApi
        from voice_studio.library import VoiceLibrary
        from voice_studio.ratelimit import RateLimiter

        limiter = RateLimiter(1, window_seconds=60.0, clock=lambda: 5000.0)
        limited = VoiceStudioApi(
            VoiceLibrary(tmp_path / "library"), rate_limiter=limiter
        )
        first = limited.handle(Request(method="GET", path="/v1/voices"))
        assert first.status == 200
        # The budget is spent: a stream request now gets 429, and no
        # generator is handed out to render against.
        second = limited.handle(
            Request(
                method="POST",
                path="/v1/speak/stream",
                body=json.dumps({"voice": "Alice", "text": "Hi."}).encode(),
            )
        )
        assert second.status == 429
        assert second.stream is None
