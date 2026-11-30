"""Demo audio effects: the same line, dry and effected.

Analyses a reference utterance in speaker B's voice into a voice
model, then speaks one sentence five ways — plain, echo, reverb,
fade + loudness, and the full chain — and prints duration, measured
pitch, peak level and similarity to the reference for each. Spoken
audio lands in ``examples/samples/`` (WAV files are gitignored —
regenerate any time with this script).

Usage: python examples/effects_demo.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from voice_studio.analyze import analyze_reference
from voice_studio.audio import write_wav
from voice_studio.clone import VoiceModel
from voice_studio.synth import SPEAKER_B, synthesize_utterance
from voice_studio.tts import speak

SAMPLE_RATE = 16000

SENTENCE = "Hello world, this is voice cloning on Mars."

CHAINS = (
    ("plain", None),
    ("echo", ["echo"]),
    ("reverb", ["reverb:mix=0.4,room=0.7"]),
    ("fade+loudness", ["fade", "loudness:target_db=-18"]),
    ("full chain", ["fade", "reverb:mix=0.3", "echo", "loudness"]),
)


def main() -> int:
    out_dir = os.path.join(os.path.dirname(__file__), "samples")
    os.makedirs(out_dir, exist_ok=True)

    reference_path = os.path.join(out_dir, "reference-b.wav")
    reference = synthesize_utterance(SPEAKER_B, duration_s=3.0, seed=1, sample_rate=SAMPLE_RATE)
    write_wav(reference_path, reference, SAMPLE_RATE)
    profile = analyze_reference(reference_path, name="speaker-b").profile
    model = VoiceModel.from_profile(profile)
    print(
        f"Reference voice: mean pitch {model.mean_f0:.0f} Hz, "
        f"brightness {model.centroid_mean:.0f} Hz"
    )
    print(f"\n{'chain':<14} {'duration':>8} {'pitch':>6} {'peak':>5} {'similarity':>10}")
    for label, effects in CHAINS:
        result = speak(SENTENCE, model, seed=1, effects=effects)
        slug = label.replace(" ", "-").replace("+", "-")
        spoken_path = os.path.join(out_dir, f"spoken-b-effects-{slug}.wav")
        write_wav(spoken_path, result.samples, SAMPLE_RATE)
        peak = float(np.max(np.abs(result.samples)))
        print(
            f"{label:<14} {result.duration_s:>7.2f}s {result.mean_f0:>5.0f} Hz "
            f"{peak:>5.2f} {result.similarity:>10.3f}"
        )
    print("\nWrote spoken-b-effects-<chain>.wav for each chain.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
