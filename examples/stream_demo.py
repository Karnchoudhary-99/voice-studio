"""Demo streaming synthesis: speak a long passage chunk by chunk.

Analyses a reference utterance in speaker B's voice into a voice
model, then speaks a multi-sentence passage in that voice — once
with :func:`voice_studio.tts.speak` (whole render up front) and
once with :func:`voice_studio.stream.iter_speech_chunks` (one
sentence-sized chunk at a time). Prints each chunk as it lands
with its duration and similarity, the time to the first chunk
versus the full render, and the assembled result's measurements;
writes the measured table to ``docs/streaming-baseline.md``
(committed: it is the baseline the README quotes).

Usage: python examples/stream_demo.py
"""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from voice_studio.analyze import analyze_reference
from voice_studio.audio import write_wav
from voice_studio.clone import VoiceModel
from voice_studio.stream import iter_speech_chunks, speak_streamed, split_text_chunks
from voice_studio.synth import SPEAKER_B, synthesize_utterance
from voice_studio.tts import speak

SAMPLE_RATE = 16000

TEXT = (
    "Hello world, this is voice cloning on Mars, and the red planet sings in a low voice. "
    "Can you hear me now, calling from the far side of the crater? "
    "The dust storm is coming, so we had better finish this broadcast soon, "
    "before the signal fades completely. "
    "Mars has two moons, and neither one ever answers back."
)


def main() -> int:
    out_dir = os.path.join(os.path.dirname(__file__), "samples")
    os.makedirs(out_dir, exist_ok=True)

    reference_path = os.path.join(out_dir, "reference-b.wav")
    reference = synthesize_utterance(SPEAKER_B, duration_s=3.0, seed=1, sample_rate=SAMPLE_RATE)
    write_wav(reference_path, reference, SAMPLE_RATE)
    profile = analyze_reference(reference_path, name="speaker-b").profile
    model = VoiceModel.from_profile(profile)

    chunks = split_text_chunks(TEXT)
    print(f"Passage: {len(TEXT)} chars, {len(chunks)} chunks")
    for i, chunk in enumerate(chunks):
        print(f"  chunk {i + 1}: {chunk!r}")

    started = time.perf_counter()
    plain = speak(TEXT, model)
    full_s = time.perf_counter() - started
    print(
        f"\nWhole render (speak): {full_s:.2f}s wall, {plain.duration_s:.2f}s audio, "
        f"similarity {plain.similarity:.3f}"
    )

    started = time.perf_counter()
    streamed = []
    first_s = None
    for chunk in iter_speech_chunks(TEXT, model):
        if first_s is None:
            first_s = time.perf_counter() - started
        streamed.append(chunk)
    total_s = time.perf_counter() - started
    assembled = speak_streamed(TEXT, model)
    first = streamed[0]
    print(f"First chunk ({first.duration_s:.2f}s audio) ready after {first_s:.2f}s wall")
    for chunk in streamed:
        print(
            f"  chunk {chunk.index + 1}: {chunk.duration_s:.2f}s audio, "
            f"similarity {chunk.similarity:.3f}, starts {chunk.start_s:.2f}s"
        )
    print(
        f"Streamed total: {total_s:.2f}s wall, {assembled.duration_s:.2f}s audio, "
        f"similarity {assembled.similarity:.3f}"
    )

    out_path = os.path.join(out_dir, "spoken-b-streamed.wav")
    write_wav(out_path, assembled.samples, SAMPLE_RATE)
    print(f"Streamed audio written to {out_path}")

    baseline = (
        "# Voice Cloning Studio — streaming synthesis baseline\n"
        "\n"
        "Measured by `python examples/stream_demo.py` on synthetic speaker B\n"
        f"(passage: {len(TEXT)} chars, {len(chunks)} chunks).\n"
        "\n"
        "| path | wall time | audio | similarity |\n"
        "| --- | ---: | ---: | ---: |\n"
        f"| whole render (`speak`) | {full_s:.2f}s | {plain.duration_s:.2f}s | {plain.similarity:.3f} |\n"
        f"| first streamed chunk | {first_s:.2f}s | {first.duration_s:.2f}s | {first.similarity:.3f} |\n"
        f"| streamed, assembled | {total_s:.2f}s | {assembled.duration_s:.2f}s | {assembled.similarity:.3f} |\n"
        "\n"
        "The first chunk lands well before the whole passage is rendered, "
        "so playback can start while later sentences are still synthesising; "
        "the assembled streamed audio matches the whole render's duration "
        "and similarity, because each chunk is the same sentence-level "
        "plan rendered with the same voice.\n"
    )
    baseline_path = os.path.join(os.path.dirname(__file__), "..", "docs", "streaming-baseline.md")
    with open(baseline_path, "w", encoding="utf-8") as handle:
        handle.write(baseline)
    print(f"Baseline written to {baseline_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
