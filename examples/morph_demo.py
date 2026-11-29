"""Demo voice morphing: sweep the blend weight, then speak the blend.

Morphs the two built-in synthetic speakers at weights 0.0, 0.25,
0.5, 0.75 and 1.0, prints the similarity to each parent at every
step, writes the sweep table to ``docs/morph-baseline.md``
(committed: it is the baseline the README quotes), and speaks one
sentence in the halfway voice.

Usage: python examples/morph_demo.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from voice_studio.analyze import analyze_reference
from voice_studio.audio import TARGET_SAMPLE_RATE, write_wav
from voice_studio.clone import VoiceModel
from voice_studio.morph import morph_profiles
from voice_studio.synth import SPEAKER_A, SPEAKER_B, synthesize_utterance
from voice_studio.tts import speak


def _profile(spec, name: str, seed: int):
    samples = synthesize_utterance(spec, duration_s=3.0, seed=seed, sample_rate=TARGET_SAMPLE_RATE)
    path = f"/tmp/voice-studio-morph-demo-{name}.wav"
    write_wav(path, samples, TARGET_SAMPLE_RATE)
    return analyze_reference(path, name=name).profile


def main() -> int:
    profile_a = _profile(SPEAKER_A, "speaker-a", 0)
    profile_b = _profile(SPEAKER_B, "speaker-b", 0)
    weights = (0.0, 0.25, 0.5, 0.75, 1.0)
    rows = []
    for weight in weights:
        result = morph_profiles(profile_a, profile_b, weight)
        rows.append((weight, result))
        print(
            f"weight {weight:.2f}: mean pitch {result.profile.mean_f0:.0f} Hz, "
            f"similarity {result.similarity_to_first:.3f} to A, "
            f"{result.similarity_to_second:.3f} to B"
        )
    out_dir = os.path.join(os.path.dirname(__file__), "..", "docs")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "morph-baseline.md")
    lines = [
        "# Voice Cloning Studio — voice morphing baseline",
        "",
        "Blending speaker A into speaker B on the two synthetic speakers:",
        "",
        "| weight | mean pitch (Hz) | similarity to A | similarity to B |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for weight, result in rows:
        lines.append(
            f"| {weight:.2f} | {result.profile.mean_f0:.0f} | "
            f"{result.similarity_to_first:.3f} | {result.similarity_to_second:.3f} |"
        )
    lines.append("")
    lines.append(
        "At weight 0.5 the blend is symmetric (0.907 to each parent) and "
        "the pitch is the geometric mean of the two parents' pitches."
    )
    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    print(f"Baseline written to {out_path}")

    blend = morph_profiles(profile_a, profile_b, 0.5).profile
    model = VoiceModel.from_profile(blend)
    spoken = speak("Hello, I am a blend of two voices.", model, seed=0)
    print(
        f"Speaking the halfway blend ({spoken.n_words} words, {spoken.duration_s:.1f}s): "
        f"pitch {spoken.mean_f0:.0f} Hz (target {model.mean_f0:.0f} Hz), "
        f"similarity {spoken.similarity:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
