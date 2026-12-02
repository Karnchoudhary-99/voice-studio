"""Demo voice activity detection on clean and degraded clips.

Builds a clean reference plus deliberately awkward copies of it
(leading/trailing silence, two utterances split by a pause, steady
noise, pure silence), detects the speech segments of each, and
writes the measured table to ``docs/vad-baseline.md`` (committed:
it is the baseline the README quotes).

Usage: python examples/vad_demo.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from voice_studio.synth import SPEAKER_A, synthesize_utterance
from voice_studio.vad import detect_speech, extract_speech, speech_ratio

SAMPLE_RATE = 16000


def _cases() -> list[tuple[str, np.ndarray]]:
    rng = np.random.default_rng(0)
    clean = synthesize_utterance(SPEAKER_A, duration_s=3.0, seed=1, sample_rate=SAMPLE_RATE)
    second = synthesize_utterance(SPEAKER_A, duration_s=2.0, seed=2, sample_rate=SAMPLE_RATE)
    silence = np.zeros(SAMPLE_RATE, dtype=np.float32)
    return [
        ("clean 3 s", clean),
        (
            "padded (1 s silence each side)",
            np.concatenate([silence, clean, silence]),
        ),
        (
            "two utterances, 0.6 s gap",
            np.concatenate([clean, np.zeros(int(0.6 * SAMPLE_RATE), dtype=np.float32), second]),
        ),
        (
            "noisy (RMS 0.02)",
            np.concatenate([silence, clean, silence])
            + rng.normal(0, 0.02, 5 * SAMPLE_RATE).astype(np.float32),
        ),
        ("silence", np.zeros(3 * SAMPLE_RATE, dtype=np.float32)),
    ]


def format_baseline(rows: list[tuple[str, list, float, float]]) -> str:
    lines = [
        "# Voice Cloning Studio — voice activity detection baseline",
        "",
        "Measured by `python examples/vad_demo.py` on synthetic speaker A",
        "(3 s reference, seed 1) and deliberately awkward copies of it.",
        "",
        "| clip | segments | speech | ratio | segment times (s) |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for label, segments, speech_s, ratio in rows:
        times = ", ".join(f"{s.start_s:.2f}-{s.end_s:.2f}" for s in segments) if segments else "—"
        lines.append(f"| {label} | {len(segments)} | {speech_s:.2f}s | {ratio:.0%} | {times} |")
    lines.append("")
    lines.append("The padded clip finds the one utterance inside the silence,")
    lines.append("the two-utterance clip splits on the 0.6 s gap (the 250 ms")
    lines.append("hangover only bridges shorter pauses), and steady noise does")
    lines.append("not invent speech in the silence. `--extract` keeps just the")
    lines.append("speech: the padded clip shrinks from 5.0 s to just over")
    lines.append("3.0 s of utterance plus the 50 ms of padding kept per segment edge.")
    return "\n".join(lines) + "\n"


def main() -> int:
    rows = []
    for label, samples in _cases():
        segments = detect_speech(samples, SAMPLE_RATE)
        speech_s = sum(s.duration_s for s in segments)
        ratio = speech_ratio(samples, SAMPLE_RATE)
        rows.append((label, segments, speech_s, ratio))
    print(f"{'clip':<34} {'segments':>8} {'speech':>7} {'ratio':>6}")
    for label, segments, speech_s, ratio in rows:
        times = ", ".join(f"{s.start_s:.2f}-{s.end_s:.2f}" for s in segments) if segments else "—"
        print(f"{label:<34} {len(segments):>8} {speech_s:>6.2f}s {ratio:>5.0%}  {times}")
    padded = _cases()[1][1]
    extracted = extract_speech(padded, SAMPLE_RATE)
    print(
        f"\n--extract on the padded clip: {len(padded) / SAMPLE_RATE:.1f}s -> "
        f"{len(extracted) / SAMPLE_RATE:.2f}s of speech-only audio"
    )
    out_dir = os.path.join(os.path.dirname(__file__), "..", "docs")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "vad-baseline.md")
    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write(format_baseline(rows))
    print(f"\nBaseline written to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
