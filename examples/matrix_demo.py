"""Demo the voice similarity matrix on the synthetic speakers.

Builds a three-voice library (two recordings of speaker A under
different names, one of speaker B), writes the Markdown matrix report
to ``docs/matrix-baseline.md`` (committed: it is the baseline the
README quotes), and prints the headline plus each voice's nearest
neighbour so the duplicate cluster is visible end to end.

Usage: python examples/matrix_demo.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from voice_studio.analyze import analyze_reference
from voice_studio.audio import TARGET_SAMPLE_RATE, write_wav
from voice_studio.library import VoiceLibrary
from voice_studio.matrix import build_matrix_report, format_matrix_report
from voice_studio.synth import SPEAKER_A, SPEAKER_B, synthesize_utterance


def main() -> int:
    library = VoiceLibrary("/tmp/voice-studio-matrix-demo-library")
    for spec, seed, name in (
        (SPEAKER_A, 1, "alice"),
        (SPEAKER_A, 5, "alice-twin"),
        (SPEAKER_B, 1, "bob"),
    ):
        samples = synthesize_utterance(
            spec, duration_s=3.0, seed=seed, sample_rate=TARGET_SAMPLE_RATE
        )
        path = f"/tmp/voice-studio-matrix-demo-{name}.wav"
        write_wav(path, samples, TARGET_SAMPLE_RATE)
        library.add(
            analyze_reference(path, name=name).profile, overwrite=True
        )
    report = build_matrix_report(library)
    print(report.headline())
    out_dir = os.path.join(os.path.dirname(__file__), "..", "docs")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "matrix-baseline.md")
    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write(format_matrix_report(report))
    print(f"Report written to {out_path}")
    print()
    for name in report.names:
        neighbours = report.nearest(name, top_n=2)
        joined = ", ".join(f"{other} ({score:.3f})" for other, score in neighbours)
        print(f"{name}: nearest -> {joined}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
