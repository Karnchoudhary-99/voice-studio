"""Demo prosody transfer: the same sentence, flat vs borrowed melody.

Analyses a reference utterance in speaker B's voice into a voice
model, then speaks one sentence twice — once with the planner's own
declarative fall, once with the pitch contour of a source recording
that rises from 150 to 300 Hz — and prints the first-half vs
second-half pitch of each, so the borrowed melody is visible in the
numbers. The voice itself does not change: similarity to the
reference stays high in both cases. Spoken audio lands in
``examples/samples/`` (WAV files are gitignored — regenerate any
time with this script).

Usage: python examples/prosody_demo.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from voice_studio.analyze import analyze_reference
from voice_studio.audio import TARGET_SAMPLE_RATE, frame_signal, write_wav
from voice_studio.clone import VoiceModel
from voice_studio.features import pitch_track
from voice_studio.prosody import extract_prosody, speak_with_prosody
from voice_studio.synth import N_HARMONICS, SPEAKER_B, formant_weight, synthesize_utterance
from voice_studio.tts import speak

SAMPLE_RATE = TARGET_SAMPLE_RATE

SENTENCE = "Hello world, this is voice cloning on Mars. Can you hear me now?"


def _ramp_utterance(f0_start: float, f0_end: float, duration_s: float = 2.5) -> np.ndarray:
    """Harmonic-stack utterance whose pitch ramps linearly (phase-continuous)."""
    n = int(duration_s * SAMPLE_RATE)
    f0 = np.linspace(f0_start, f0_end, n)
    phase = 2 * np.pi * np.cumsum(f0) / SAMPLE_RATE
    harmonics = np.arange(1, N_HARMONICS + 1, dtype=np.float64)
    weights = (
        formant_weight(harmonics * ((f0_start + f0_end) / 2.0), SPEAKER_B.formants) / harmonics
    )
    signal = sum(w * np.sin(h * phase) for h, w in zip(harmonics, weights))
    peak = float(np.max(np.abs(signal)))
    return (signal * (0.8 / peak)).astype(np.float32)


def _half_mean_f0(samples: np.ndarray) -> tuple[float, float]:
    """Mean voiced F0 of the first and second halves of ``samples``."""
    frames = frame_signal(samples, SAMPLE_RATE, frame_ms=50.0, hop_ms=10.0)
    f0s = pitch_track(frames, SAMPLE_RATE)
    half = len(f0s) // 2
    first = f0s[:half][f0s[:half] > 0]
    second = f0s[half:][f0s[half:] > 0]
    return float(np.mean(first)), float(np.mean(second))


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

    source = _ramp_utterance(150, 300)
    source_path = os.path.join(out_dir, "prosody-source-rising.wav")
    write_wav(source_path, source, SAMPLE_RATE)
    contour = extract_prosody(source, SAMPLE_RATE)
    print(f"Source contour: {contour.describe()}")

    print(
        f"\n{'version':<10} {'duration':>8} {'pitch':>6} {'first half':>10} {'second half':>11} {'similarity':>10}"
    )
    neutral = speak(SENTENCE, model, seed=1)
    first, second = _half_mean_f0(neutral.samples)
    write_wav(os.path.join(out_dir, "spoken-b-prosody-neutral.wav"), neutral.samples, SAMPLE_RATE)
    print(
        f"{'neutral':<10} {neutral.duration_s:>7.2f}s {neutral.mean_f0:>5.0f} Hz "
        f"{first:>9.0f} Hz {second:>10.0f} Hz {neutral.similarity:>10.3f}"
    )
    transferred = speak_with_prosody(SENTENCE, model, source, seed=1)
    first, second = _half_mean_f0(transferred.samples)
    write_wav(
        os.path.join(out_dir, "spoken-b-prosody-rising.wav"), transferred.samples, SAMPLE_RATE
    )
    print(
        f"{'prosody':<10} {transferred.duration_s:>7.2f}s {transferred.mean_f0:>5.0f} Hz "
        f"{first:>9.0f} Hz {second:>10.0f} Hz {transferred.similarity:>10.3f}"
    )
    print("\nWrote spoken-b-prosody-neutral.wav and spoken-b-prosody-rising.wav.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
