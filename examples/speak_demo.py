"""Demo text-to-speech synthesis in a cloned voice, end to end.

Analyses a reference utterance in speaker B's voice into a voice
model, then speaks two sentences in that voice — a statement and a
question — and prints duration, measured pitch and similarity to
the reference. Spoken audio lands in ``examples/samples/`` (WAV
files are gitignored — regenerate any time with this script).

Usage: python examples/speak_demo.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from voice_studio.analyze import analyze_reference
from voice_studio.audio import write_wav
from voice_studio.clone import VoiceModel
from voice_studio.synth import SPEAKER_B, synthesize_utterance
from voice_studio.tts import speak

SAMPLE_RATE = 16000

SENTENCES = [
    "Hello world, this is voice cloning on Mars.",
    "Can you hear me now?",
]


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

    for index, sentence in enumerate(SENTENCES, start=1):
        result = speak(sentence, model, seed=index)
        spoken_path = os.path.join(out_dir, f"spoken-b-{index}.wav")
        write_wav(spoken_path, result.samples, SAMPLE_RATE)
        print(f"\nWrote {spoken_path}")
        print(f"  Text: {result.text!r}")
        print(
            f"  {result.n_words} words, {result.duration_s:.1f}s, "
            f"pitch {result.mean_f0:.0f} Hz (target {model.mean_f0:.0f} Hz), "
            f"similarity to B {result.similarity:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
