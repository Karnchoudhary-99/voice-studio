"""Demo long-form narration: a two-chapter Mars log in two voices.

Analyses reference utterances in speakers A and B into a library,
then renders a two-chapter document — Alice narrates the arrival in a
calm style, Bob takes the storm chapter excited — and writes the
combined WAV, the chapter index JSON and the SRT captions to
``examples/samples/`` (WAV files are gitignored — regenerate any time
with this script). Prints the per-chapter pitch and similarity that
show each chapter really used its own voice, plus the first SRT
entries.

Usage: python examples/narration_demo.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from voice_studio.analyze import analyze_reference
from voice_studio.audio import write_wav
from voice_studio.library import VoiceLibrary
from voice_studio.narration import parse_narration_document, render_narration, to_srt
from voice_studio.synth import SPEAKER_A, SPEAKER_B, synthesize_utterance

SAMPLE_RATE = 16000

DOCUMENT = """\
# Mars Log
@voice alice
@style calm

## Chapter One: Arrival
The dome lights came on at dawn. Nobody had slept.

The first supply run lands at noon, and the whole crew is waiting
by the airlock to see what Earth sent us this time.

## Chapter Two: The Storm
@voice bob
@style excited
Dust rolled over the ridge like a red tide. The wind hit the dome
in waves, and the whole station sang with it.
"""


def main() -> int:
    out_dir = os.path.join(os.path.dirname(__file__), "samples")
    os.makedirs(out_dir, exist_ok=True)

    library = VoiceLibrary(tempfile.mkdtemp(prefix="narration-library-"))
    for spec, seed, name in [(SPEAKER_A, 1, "alice"), (SPEAKER_B, 1, "bob")]:
        reference_path = os.path.join(out_dir, f"reference-{name}.wav")
        reference = synthesize_utterance(spec, duration_s=3.0, seed=seed, sample_rate=SAMPLE_RATE)
        write_wav(reference_path, reference, SAMPLE_RATE)
        library.add(analyze_reference(reference_path, name=name).profile)

    document = parse_narration_document(DOCUMENT)
    print(f"Document: {document.title!r}, {len(document.chapters)} chapters")
    result = render_narration(document, library)

    audio_path = os.path.join(out_dir, "narration.wav")
    write_wav(audio_path, result.samples, SAMPLE_RATE)
    print(f"\nWrote {audio_path} ({result.duration_s:.1f}s)")
    print(f"  {result.describe()}")

    index_path = os.path.join(out_dir, "narration-index.json")
    with open(index_path, "w", encoding="utf-8") as handle:
        json.dump(result.to_dict(), handle, indent=2)
    print(f"Wrote {index_path}")

    srt_path = os.path.join(out_dir, "narration.srt")
    srt = to_srt(result)
    with open(srt_path, "w", encoding="utf-8") as handle:
        handle.write(srt)
    print(f"Wrote {srt_path} ({srt.count('-->')} caption entries)")

    print("\nPer-chapter report:")
    for chapter in result.chapters:
        print(
            f"  {chapter.title!r} [{chapter.voice}, {chapter.style}]\n"
            f"    starts {chapter.start_s:.2f}s, {chapter.duration_s:.1f}s, "
            f"{chapter.n_words} words, pitch {chapter.mean_f0:.0f} Hz "
            f"(target {chapter.target_f0:.0f} Hz), "
            f"similarity {chapter.similarity:.3f}"
        )

    print("\nFirst SRT entries:")
    for block in srt.strip().split("\n\n")[:2]:
        print("  " + block.replace("\n", "\n  "))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
