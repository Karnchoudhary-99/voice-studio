"""Demo speaking styles: the same sentence in every delivery.

Analyses a reference utterance in speaker B's voice into a voice
model, then speaks one sentence in each of the six styles and prints
duration, measured pitch, peak level and similarity to the reference
— the numbers that show a style changes the delivery without losing
the voice. Spoken audio lands in ``examples/samples/`` (WAV files
are gitignored — regenerate any time with this script).

Usage: python examples/style_demo.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from voice_studio.analyze import analyze_reference
from voice_studio.audio import write_wav
from voice_studio.clone import VoiceModel
from voice_studio.style import STYLES, list_styles
from voice_studio.synth import SPEAKER_B, synthesize_utterance
from voice_studio.tts import speak

SAMPLE_RATE = 16000

SENTENCE = "Hello world, this is voice cloning on Mars. Can you hear me now?"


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
    print(f"\n{'style':<9} {'duration':>8} {'pitch':>6} {'peak':>5} {'similarity':>10}")
    for name in list_styles():
        preset = STYLES[name]
        result = speak(SENTENCE, model, seed=1, style=preset)
        spoken_path = os.path.join(out_dir, f"spoken-b-{name}.wav")
        write_wav(spoken_path, result.samples, SAMPLE_RATE)
        peak = float(np.max(np.abs(result.samples)))
        print(
            f"{name:<9} {result.duration_s:>7.2f}s {result.mean_f0:>5.0f} Hz "
            f"{peak:>5.2f} {result.similarity:>10.3f}"
        )
    print("\nWrote spoken-b-<style>.wav for each style.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
