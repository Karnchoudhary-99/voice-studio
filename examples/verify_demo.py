"""Demo speaker verification: calibrate the threshold, then verify clips.

Measures the EER threshold on the two built-in synthetic speakers,
writes the calibration report to ``docs/verification-baseline.md``
(committed: it is the baseline the README quotes), then verifies
one genuine clip and one impostor clip against a speaker-A profile
so the accept/reject decision is visible end to end.

Usage: python examples/verify_demo.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from voice_studio.analyze import analyze_reference
from voice_studio.audio import TARGET_SAMPLE_RATE, write_wav
from voice_studio.synth import SPEAKER_A, SPEAKER_B, synthesize_utterance
from voice_studio.verify import (
    evaluate_verification,
    format_verification_report,
    verify_samples,
)


def main() -> int:
    report = evaluate_verification(seed=0)
    print(report.headline())
    out_dir = os.path.join(os.path.dirname(__file__), "..", "docs")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "verification-baseline.md")
    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write(format_verification_report(report))
    print(f"Report written to {out_path}")
    print()

    # One profile, two fresh clips: same speaker (accept) and the
    # other speaker (reject).
    reference = synthesize_utterance(
        SPEAKER_A, duration_s=3.0, seed=0, sample_rate=TARGET_SAMPLE_RATE
    )
    ref_path = "/tmp/voice-studio-verify-demo-ref.wav"
    write_wav(ref_path, reference, TARGET_SAMPLE_RATE)
    profile = analyze_reference(ref_path, name="speaker-a").profile
    for label, spec, seed in (
        ("genuine (speaker A)", SPEAKER_A, 21),
        ("impostor (speaker B)", SPEAKER_B, 21),
    ):
        clip = synthesize_utterance(spec, duration_s=3.0, seed=seed, sample_rate=TARGET_SAMPLE_RATE)
        result = verify_samples(clip, TARGET_SAMPLE_RATE, profile)
        print(f"{label}: {result.describe()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
