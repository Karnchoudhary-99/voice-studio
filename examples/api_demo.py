"""Demo the HTTP API end to end — in-process, no socket.

Every endpoint is exercised through the pure
:class:`voice_studio.api.VoiceStudioApi` handler with synthetic
voices: health, analyse, compare, clone, speak, speak/stream,
evaluate, verify, identify, and the voice-library CRUD routes. The
live-server tour with curl is ``examples/api.sh`` (run it against
``voice-studio serve``).

Usage: python examples/api_demo.py
"""

from __future__ import annotations

import base64
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from voice_studio.api import Request, VoiceStudioApi
from voice_studio.audio import TARGET_SAMPLE_RATE, write_wav_bytes
from voice_studio.library import VoiceLibrary
from voice_studio.synth import SPEAKER_A, SPEAKER_B, synthesize_utterance

SAMPLE_RATE = TARGET_SAMPLE_RATE


def _wav_b64(spec, seed, duration_s=3.0):
    samples = synthesize_utterance(spec, duration_s=duration_s, seed=seed, sample_rate=SAMPLE_RATE)
    return base64.b64encode(write_wav_bytes(samples, SAMPLE_RATE)).decode("ascii")


def _call(api, method, path, body=None):
    raw = b"" if body is None else json.dumps(body).encode("utf-8")
    response = api.handle(Request(method=method, path=path, body=raw))
    assert response.status < 300, (method, path, response.payload)
    return response.payload


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        api = VoiceStudioApi(VoiceLibrary(os.path.join(tmp, "library")))
        print("GET /health:", _call(api, "GET", "/health"))

        alice_wav = _wav_b64(SPEAKER_A, seed=1)
        profile = _call(api, "POST", "/v1/analyze", {"wav_base64": alice_wav, "name": "alice"})[
            "profile"
        ]
        print(f"POST /v1/analyze: alice at {profile['mean_f0']:.0f} Hz")

        compared = _call(
            api,
            "POST",
            "/v1/compare",
            {"wav_a_base64": alice_wav, "wav_b_base64": _wav_b64(SPEAKER_A, seed=2)},
        )
        print(
            f"POST /v1/compare: same speaker similarity "
            f"{compared['similarity']:.3f} ({compared['verdict']})"
        )

        _call(api, "POST", "/v1/voices", {"profile": profile, "tags": ["demo"]})
        print("POST /v1/voices: alice saved to the library")
        voices = _call(api, "GET", "/v1/voices")["voices"]
        print(f"GET /v1/voices: {len(voices)} voice(s) — {[v['name'] for v in voices]}")

        cloned = _call(
            api,
            "POST",
            "/v1/clone",
            {"voice": "alice", "wav_base64": _wav_b64(SPEAKER_B, seed=5)},
        )
        print(
            f"POST /v1/clone: {cloned['source_f0']:.0f} Hz -> "
            f"{cloned['target_f0']:.0f} Hz, similarity {cloned['similarity']:.3f}"
        )

        spoken = _call(api, "POST", "/v1/speak", {"voice": "alice", "text": "Hello from Mars."})
        print(
            f"POST /v1/speak: {spoken['n_words']} words, "
            f"{spoken['duration_s']:.1f}s, similarity {spoken['similarity']:.3f}"
        )

        # Streaming speak: the handler returns a generator of NDJSON
        # lines, consumed here the way the server adapter consumes it.
        stream_response = api.handle(
            Request(
                method="POST",
                path="/v1/speak/stream",
                body=json.dumps(
                    {
                        "voice": "alice",
                        "text": (
                            "Hello Mars, welcome to the red planet where the dust "
                            "storms rage for weeks on end. Good evening from the "
                            "dome, the lights are on and the crowd is roaring."
                        ),
                    }
                ).encode("utf-8"),
            )
        )
        assert stream_response.status == 200, stream_response.payload
        stream_events = [
            json.loads(line)
            for line in b"".join(stream_response.stream).decode("utf-8").strip().split("\n")
        ]
        stream_chunks = [e for e in stream_events if e["event"] == "chunk"]
        stream_done = [e for e in stream_events if e["event"] == "done"][0]
        print(
            f"POST /v1/speak/stream: {len(stream_chunks)} chunk(s), "
            f"{stream_done['duration_s']:.1f}s total, first chunk "
            f"similarity {stream_chunks[0]['similarity']:.3f}"
        )

        identified = _call(
            api, "POST", "/v1/identify", {"wav_base64": _wav_b64(SPEAKER_A, seed=5)}
        )
        print(
            f"POST /v1/identify: best {identified['best']['voice']!r} at "
            f"{identified['best']['similarity']:.3f} — "
            f"{'identified' if identified['identified'] else 'unknown'}"
        )

        evaluation = _call(
            api,
            "POST",
            "/v1/evaluate",
            {"voice": "alice", "wav_base64": _wav_b64(SPEAKER_A, seed=3)},
        )
        print(
            f"POST /v1/evaluate: {evaluation['summary']} — "
            f"{'passed' if evaluation['passed'] else 'failed'}"
        )

        verified = _call(
            api,
            "POST",
            "/v1/verify",
            {"voice": "alice", "wav_base64": _wav_b64(SPEAKER_A, seed=4)},
        )
        print(f"POST /v1/verify: {verified['summary']}")
        impostor = _call(
            api,
            "POST",
            "/v1/verify",
            {"voice": "alice", "wav_base64": _wav_b64(SPEAKER_B, seed=4)},
        )
        print(f"POST /v1/verify (impostor): {impostor['summary']}")

        # A second voice, so the dialogue has someone to talk to.
        bob_profile = _call(
            api, "POST", "/v1/analyze", {"wav_base64": _wav_b64(SPEAKER_B, seed=1), "name": "bob"}
        )["profile"]
        _call(api, "POST", "/v1/voices", {"profile": bob_profile})
        print("POST /v1/voices: bob saved to the library")
        dialogue = _call(
            api,
            "POST",
            "/v1/dialogue",
            {"script": "[alice] Hello, Bob.\n[bob] Hi, Alice.", "gap_s": 0.4},
        )
        print(
            f"POST /v1/dialogue: {dialogue['n_lines']} turns, "
            f"{dialogue['duration_s']:.1f} s, mean similarity "
            f"{dialogue['mean_similarity']:.3f}"
        )

        narration = _call(
            api,
            "POST",
            "/v1/narrate",
            {
                "document": (
                    "# Mars Log\n@voice alice\n@style calm\n\n"
                    "## Chapter One: Arrival\nThe dome lights came on at dawn.\n\n"
                    "## Chapter Two: The Storm\n@voice bob\n@style excited\n"
                    "Dust rolled over the ridge like a red tide."
                ),
                "srt": True,
            },
        )
        print(
            f"POST /v1/narrate: {narration['n_chapters']} chapters, "
            f"{narration['n_words']} words, {narration['duration_s']:.1f} s, "
            f"mean similarity {narration['mean_similarity']:.3f}, "
            f"{narration['srt'].count(' --> ')} SRT entries"
        )

        _call(api, "DELETE", "/v1/voices/alice")
        print("DELETE /v1/voices/alice: removed")
        _call(api, "DELETE", "/v1/voices/bob")
        print("DELETE /v1/voices/bob: removed")
        print(f"GET /v1/voices: {len(_call(api, 'GET', '/v1/voices')['voices'])} voice(s) left")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
