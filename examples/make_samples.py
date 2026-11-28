"""Generate sample reference recordings from the synthetic speakers.

Writes two 3-second utterances per speaker into ``examples/samples/``
(WAV files are gitignored — regenerate any time with this script),
then prints the similarity matrix to show the embedding separating
the two voices.

Usage: python examples/make_samples.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from voice_studio.analyze import analyze_reference
from voice_studio.audio import write_wav
from voice_studio.embedding import cosine_similarity
from voice_studio.synth import SPEAKER_A, SPEAKER_B, synthesize_utterance

SAMPLE_RATE = 16000


def main() -> int:
    out_dir = os.path.join(os.path.dirname(__file__), "samples")
    os.makedirs(out_dir, exist_ok=True)
    profiles = {}
    for spec in (SPEAKER_A, SPEAKER_B):
        for seed in (1, 2):
            path = os.path.join(out_dir, f"{spec.name}-{seed}.wav")
            samples = synthesize_utterance(spec, duration_s=3.0, seed=seed, sample_rate=SAMPLE_RATE)
            write_wav(path, samples, SAMPLE_RATE)
            profiles[f"{spec.name}-{seed}"] = analyze_reference(path, name=spec.name).profile
            print(f"Wrote {path}")
    names = sorted(profiles)
    print("\nCosine similarity matrix (same speaker should score higher):")
    print(" " * 14 + "".join(f"{name:>14}" for name in names))
    for name_a in names:
        row = "".join(
            f"{cosine_similarity(profiles[name_a].embedding, profiles[name_b].embedding):14.3f}"
            for name_b in names
        )
        print(f"{name_a:>14}{row}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
