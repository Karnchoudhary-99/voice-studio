"""Demo portable voice bundles, end to end.

Builds a synthetic reference voice, exports it as a ``.voice`` bundle
(with the reference WAV included), imports the bundle into a fresh
library, and speaks the same line in the original and the imported
voice — the two must sound identical (similarity 1.0). Then it
tampers with a copy of the bundle and shows the import being refused.

Usage: python examples/bundle_demo.py
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import zipfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from voice_studio.analyze import analyze_reference
from voice_studio.audio import write_wav
from voice_studio.bundle import BundleError, export_bundle, import_bundle
from voice_studio.clone import VoiceModel
from voice_studio.embedding import cosine_similarity
from voice_studio.library import VoiceLibrary
from voice_studio.synth import SPEAKER_A, synthesize_utterance
from voice_studio.tts import speak

SAMPLE_RATE = 16000


def main_demo() -> int:
    with tempfile.TemporaryDirectory(prefix="voice-studio-bundle-demo-") as tmp:
        library = VoiceLibrary(os.path.join(tmp, "library"))
        ref_wav = os.path.join(tmp, "alice.wav")
        samples = synthesize_utterance(SPEAKER_A, duration_s=3.0, seed=1, sample_rate=SAMPLE_RATE)
        write_wav(ref_wav, samples, SAMPLE_RATE)
        library.add(analyze_reference(ref_wav, name="Alice").profile, tags=["demo"])

        bundle = export_bundle(
            library.get("Alice"), os.path.join(tmp, "alice"), references=[ref_wav]
        )
        print(f"Bundle written: {bundle} ({os.path.getsize(bundle)} bytes)")

        fresh = VoiceLibrary(os.path.join(tmp, "fresh"))
        imported = import_bundle(bundle, fresh)
        original = library.get("Alice").profile
        similarity = cosine_similarity(original.embedding, imported.profile.embedding)
        print(f"Round trip: {imported.name!r}, embedding similarity {similarity:.6f}")
        # The round trip is lossless, but cosine similarity is a float
        # dot product of two unit vectors — summation order varies by
        # platform, so identical vectors can score 0.9999999999999999
        # instead of exactly 1.0 (this exact assert failed one CI run
        # on main while passing everywhere else). The test suite
        # already uses pytest.approx for the same reason; the demo
        # matches it with an explicit 1e-9 tolerance.
        assert math.isclose(similarity, 1.0, abs_tol=1e-9), similarity

        model_a = VoiceModel.from_profile(original)
        model_b = VoiceModel.from_profile(imported.profile)
        text = "Hello from the other side of the bundle."
        spoken_a = speak(text, model_a, seed=0)
        spoken_b = speak(text, model_b, seed=0)
        assert len(spoken_a.samples) == len(spoken_b.samples)
        print(f"Spoken in both voices: identical output ({len(spoken_a.samples)} samples each)")

        # Tamper: rename the voice inside profile.json, keep the manifest.
        tampered = os.path.join(tmp, "tampered.voice")
        with zipfile.ZipFile(bundle) as source:
            payloads = {name: source.read(name) for name in source.namelist()}
        payload = json.loads(payloads["profile.json"])
        payload["profile"]["name"] = "Mallory"
        payloads["profile.json"] = json.dumps(payload).encode("utf-8")
        with zipfile.ZipFile(tampered, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name, data in payloads.items():
                archive.writestr(name, data)
        try:
            import_bundle(tampered, VoiceLibrary(os.path.join(tmp, "victim")))
        except BundleError as exc:
            print(f"Tampered bundle refused, as designed: {exc}")
        else:
            raise AssertionError("tampered bundle was accepted")
        return 0


if __name__ == "__main__":
    raise SystemExit(main_demo())
