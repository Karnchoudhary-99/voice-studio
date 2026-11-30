"""Demo SSML-lite markup: the same voice, steered by tags in the text.

Analyses a reference utterance in speaker B's voice into a voice
model, then speaks a set of SSML-marked sentences and prints
duration, measured pitch and similarity to the reference — the
numbers that show each tag doing what it promises (a break adds
silence, a fast prosody shortens the read, emphasis makes one word
relatively louder). Spoken audio lands in ``examples/samples/``
(WAV files are gitignored — regenerate any time with this script).

Usage: python examples/ssml_demo.py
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

# (label, text, ssml?)
CASES = [
    ("plain", "Wait for it. Now go.", False),
    ("1s break", "Wait for it. <break time=\"1s\"/> Now go.", True),
    ("strong break", "Wait for it. <break strength=\"strong\"/> Now go.", True),
    ("fast prosody", "<prosody rate=\"fast\">Quick brown fox jumps.</prosody>", True),
    ("slow prosody", "<prosody rate=\"slow\">Quick brown fox jumps.</prosody>", True),
    ("high pitch", "<prosody pitch=\"+4st\">Higher and higher.</prosody>", True),
    ("emphasis", "<emphasis level=\"strong\">Listen</emphasis> now.", True),
    ("digits", "The code is <say-as interpret-as=\"digits\">123</say-as>.", True),
    ("paragraphs", "<p>First paragraph.</p><p>Second paragraph.</p>", True),
]


def _word_rms(samples: np.ndarray, start_s: float, end_s: float) -> float:
    """RMS of one slice of the audio (for the emphasis comparison)."""
    start = int(start_s * SAMPLE_RATE)
    end = int(end_s * SAMPLE_RATE)
    return float(np.sqrt(np.mean(samples[start:end] ** 2)))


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
    print(f"\n{'case':<14} {'duration':>8} {'pitch':>6} {'similarity':>10}")
    for label, text, ssml in CASES:
        result = speak(text, model, seed=1, ssml=ssml)
        spoken_path = os.path.join(out_dir, f"spoken-b-ssml-{label.replace(' ', '-')}.wav")
        write_wav(spoken_path, result.samples, SAMPLE_RATE)
        print(
            f"{label:<14} {result.duration_s:>7.2f}s {result.mean_f0:>5.0f} Hz "
            f"{result.similarity:>10.3f}"
        )
    # Emphasis is relative loudness (speak() peak-normalises the whole
    # clip), so compare the first word against the rest of the same
    # clip: the emphasised word should stand out further.
    marked = speak("<emphasis level=\"strong\">Listen</emphasis> now.", model, seed=1, ssml=True)
    plain = speak("Listen now.", model, seed=1)
    marked_ratio = _word_rms(marked.samples, 0.0, 0.6) / _word_rms(
        marked.samples, 0.6, marked.duration_s
    )
    plain_ratio = _word_rms(plain.samples, 0.0, 0.6) / _word_rms(
        plain.samples, 0.6, plain.duration_s
    )
    print(
        f"\nEmphasis: first-word vs rest of clip {marked_ratio:.2f}x (marked) "
        f"vs {plain_ratio:.2f}x (plain)."
    )
    print("\nWrote spoken-b-ssml-<case>.wav for each case.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
