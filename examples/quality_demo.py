"""Demo reference quality assessment on clean and degraded clips.

Assesses a clean reference plus deliberately degraded copies of it
(noisy, clipped, too short, mostly silence, very quiet) and prints
the verdict for each, then writes the measured table to
``docs/quality-baseline.md`` (committed: it is the baseline the
README quotes).

Usage: python examples/quality_demo.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from voice_studio.quality import assess_reference
from voice_studio.synth import SPEAKER_A, synthesize_utterance

SAMPLE_RATE = 16000


def _cases() -> list[tuple[str, np.ndarray]]:
    rng = np.random.default_rng(0)
    clean = synthesize_utterance(SPEAKER_A, duration_s=3.0, seed=1, sample_rate=SAMPLE_RATE)
    return [
        ("clean 3 s", clean),
        ("noisy (RMS 0.05)", clean + rng.normal(0, 0.05, len(clean)).astype(np.float32)),
        ("very noisy (RMS 0.12)", clean + rng.normal(0, 0.12, len(clean)).astype(np.float32)),
        ("clipped (x3)", np.clip(clean * 3.0, -1.0, 1.0)),
        ("too short (0.5 s)", clean[:8000]),
        (
            "mostly silence",
            np.concatenate(
                [np.zeros(32000, dtype=np.float32), clean, np.zeros(32000, dtype=np.float32)]
            ),
        ),
        ("very quiet (x0.02)", clean * 0.02),
        ("silence", np.zeros(48000, dtype=np.float32)),
    ]


def format_baseline(rows: list[tuple[str, object]]) -> str:
    lines = [
        "# Voice Cloning Studio — reference quality baseline",
        "",
        "Measured by `python examples/quality_demo.py` on synthetic speaker A",
        "(3 s reference, seed 1) and deliberately degraded copies of it.",
        "",
        "| clip | verdict | voiced | SNR | clipped | issues |",
        "| --- | --- | ---: | ---: | ---: | --- |",
    ]
    for label, quality in rows:
        snr = "—" if quality.snr_db is None else f"{quality.snr_db:.0f} dB"
        issues = "; ".join(quality.issues) if quality.issues else "none"
        lines.append(
            f"| {label} | {quality.verdict} | {quality.voiced_duration_s:.1f}s "
            f"({quality.voiced_fraction:.0%}) | {snr} | {quality.clipping_fraction:.1%} | {issues} |"
        )
    lines.append("")
    lines.append("A clean 3 s reference scores `excellent`; every degradation")
    lines.append("moves the verdict down and names the fix — that is the point")
    lines.append("of the check: catch a bad recording before cloning from it.")
    return "\n".join(lines) + "\n"


def main() -> int:
    rows = [(label, assess_reference(samples, SAMPLE_RATE)) for label, samples in _cases()]
    print(f"{'clip':<22} {'verdict':<10} {'voiced':>8} {'SNR':>7} {'clipped':>8}")
    for label, quality in rows:
        snr = "—" if quality.snr_db is None else f"{quality.snr_db:.0f} dB"
        print(
            f"{label:<22} {quality.verdict:<10} {quality.voiced_duration_s:>7.1f}s "
            f"{snr:>7} {quality.clipping_fraction:>7.1%}"
        )
        for issue in quality.issues:
            print(f"{'':<22} issue: {issue}")
    out_dir = os.path.join(os.path.dirname(__file__), "..", "docs")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "quality-baseline.md")
    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write(format_baseline(rows))
    print(f"\nBaseline written to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
