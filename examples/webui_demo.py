"""Demo the browser Web UI end to end — over a real local HTTP server.

Starts the studio server on an ephemeral localhost port, then drives
it with ``urllib`` exactly as a browser would: fetch ``GET /`` (the
Web UI page), ``GET /health``, and a full round trip through the live
server — analyse a synthetic reference, save it to the library, speak
text in the new voice, and check the returned WAV decodes.

The page itself is exercised in-process by ``tests/test_webui.py``;
this demo proves the server adapter sends it with the right
``Content-Type`` and that the JSON endpoints behind it work live.

Usage: python examples/webui_demo.py
"""

from __future__ import annotations

import base64
import json
import os
import sys
import tempfile
import threading
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from voice_studio.audio import TARGET_SAMPLE_RATE, load_wav_bytes, write_wav_bytes
from voice_studio.library import VoiceLibrary
from voice_studio.server import make_server
from voice_studio.synth import SPEAKER_A, synthesize_utterance

SAMPLE_RATE = TARGET_SAMPLE_RATE


def _request(url: str, body: dict | None = None) -> tuple[int, bytes, str]:
    """One HTTP round trip; returns (status, body, content-type)."""
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(url, data=data, method="GET" if body is None else "POST")
    if data is not None:
        request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, response.read(), response.headers.get_content_type()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(), exc.headers.get_content_type()


def _wav_b64(spec, seed, duration_s=3.0):
    samples = synthesize_utterance(spec, duration_s=duration_s, seed=seed, sample_rate=SAMPLE_RATE)
    return base64.b64encode(write_wav_bytes(samples, SAMPLE_RATE)).decode("ascii")


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        server = make_server("127.0.0.1", 0, VoiceLibrary(os.path.join(tmp, "library")))
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{port}"
        try:
            status, body, content_type = _request(base + "/")
            assert status == 200, status
            assert content_type == "text/html", content_type
            html = body.decode("utf-8")
            assert "<title>Voice Cloning Studio</title>" in html
            assert "/v1/speak" in html
            print(f"GET /: Web UI page served ({len(body)} bytes, {content_type})")

            status, body, _ = _request(base + "/health")
            assert status == 200, status
            assert json.loads(body)["status"] == "ok"
            print("GET /health: ok")

            alice_wav = _wav_b64(SPEAKER_A, seed=1)
            status, body, _ = _request(
                base + "/v1/analyze", {"wav_base64": alice_wav, "name": "alice"}
            )
            assert status == 200, body
            profile = json.loads(body)["profile"]
            print(f"POST /v1/analyze: alice at {profile['mean_f0']:.0f} Hz")

            status, body, _ = _request(base + "/v1/voices", {"profile": profile})
            assert status == 201, body
            print("POST /v1/voices: alice saved to the library")

            # A second voice, so the dialogue form has someone to talk to.
            from voice_studio.synth import SPEAKER_B

            bob_wav = _wav_b64(SPEAKER_B, seed=1)
            status, body, _ = _request(
                base + "/v1/analyze", {"wav_base64": bob_wav, "name": "bob"}
            )
            assert status == 200, body
            status, body, _ = _request(
                base + "/v1/voices", {"profile": json.loads(body)["profile"]}
            )
            assert status == 201, body
            print("POST /v1/voices: bob saved to the library")

            # The dialogue form posts a [voice]-tagged script and gets
            # the joined conversation back.
            assert "dialogue-script" in html
            assert "/v1/dialogue" in html
            status, body, _ = _request(
                base + "/v1/dialogue",
                {"script": "[alice] Hello, Bob.\n[bob] Hi, Alice.", "gap_s": 0.4},
            )
            assert status == 200, body
            dialogue = json.loads(body)
            assert dialogue["n_lines"] == 2
            assert dialogue["lines"][0]["voice"] == "alice"
            assert dialogue["lines"][1]["voice"] == "bob"
            samples, rate = load_wav_bytes(base64.b64decode(dialogue["wav_base64"]))
            assert rate == SAMPLE_RATE and len(samples) > 0
            print(
                f"POST /v1/dialogue: {dialogue['n_lines']} turns, "
                f"{dialogue['duration_s']:.1f} s, mean similarity "
                f"{dialogue['mean_similarity']:.3f}"
            )

            status, body, _ = _request(
                base + "/v1/speak",
                {"voice": "alice", "text": "Hello from the Web UI.", "style": "happy"},
            )
            assert status == 200, body
            spoken = json.loads(body)
            samples, rate = load_wav_bytes(base64.b64decode(spoken["wav_base64"]))
            assert rate == SAMPLE_RATE and len(samples) > 0
            print(
                f"POST /v1/speak: {spoken['n_words']} words, "
                f"{spoken['duration_s']:.1f} s, similarity {spoken['similarity']:.3f}"
            )

            # The speak form's new controls ride the same endpoint:
            # a lexicon plus an effects chain.
            assert "speak-lexicon" in html
            assert 'class="speak-effect"' in html
            status, body, _ = _request(
                base + "/v1/speak",
                {
                    "voice": "alice",
                    "text": "I know SQL.",
                    "lexicon": {"SQL": "sequel"},
                    "effects": ["echo"],
                },
            )
            assert status == 200, body
            spoken = json.loads(body)
            assert spoken["text"] == "i know sequel."
            assert spoken["lexicon_entries"] == 1
            assert spoken["effects"] == ["echo"]
            samples, rate = load_wav_bytes(base64.b64decode(spoken["wav_base64"]))
            assert rate == SAMPLE_RATE and len(samples) > 0
            print(
                f"POST /v1/speak (lexicon + echo): {spoken['text']!r}, "
                f"{spoken['duration_s']:.1f} s, similarity {spoken['similarity']:.3f}"
            )
            print(f"\nOpen the Web UI at {base}/")
            return 0
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    raise SystemExit(main())
