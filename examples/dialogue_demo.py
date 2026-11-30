"""Demo multi-speaker dialogue: a short conversation on Mars.

Analyses reference utterances in speakers A and B into a library,
then renders the same three-turn script twice — once with a silence
gap between turns and once with a crossfade — and prints the
per-turn pitch and similarity that show each turn really used its
own voice. Spoken audio lands in ``examples/samples/`` (WAV files
are gitignored — regenerate any time with this script).

Usage: python examples/dialogue_demo.py
"""

from __future__ import annotations

import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from voice_studio.analyze import analyze_reference
from voice_studio.audio import write_wav
from voice_studio.dialogue import parse_dialogue_script, render_dialogue
from voice_studio.library import VoiceLibrary
from voice_studio.synth import SPEAKER_A, SPEAKER_B, synthesize_utterance

SAMPLE_RATE = 16000

SCRIPT = """\
# Two friends on Mars, after the launch.
[alice] Hello, Bob. Did you see the launch?
[bob:excited] I did! The whole dome was shaking.
[alice] Then we should watch the replay tonight.
"""


def main() -> int:
    out_dir = os.path.join(os.path.dirname(__file__), "samples")
    os.makedirs(out_dir, exist_ok=True)

    library = VoiceLibrary(tempfile.mkdtemp(prefix="dialogue-library-"))
    for spec, seed, name in [(SPEAKER_A, 1, "alice"), (SPEAKER_B, 1, "bob")]:
        reference_path = os.path.join(out_dir, f"reference-{name}.wav")
        reference = synthesize_utterance(spec, duration_s=3.0, seed=seed, sample_rate=SAMPLE_RATE)
        write_wav(reference_path, reference, SAMPLE_RATE)
        library.add(analyze_reference(reference_path, name=name).profile)

    lines = parse_dialogue_script(SCRIPT)
    print(f"Script: {len(lines)} turns")

    gapped = render_dialogue(lines, library, gap_s=0.4)
    gapped_path = os.path.join(out_dir, "dialogue-gap.wav")
    write_wav(gapped_path, gapped.samples, SAMPLE_RATE)
    print(f"\nWrote {gapped_path} ({gapped.duration_s:.1f}s, 0.4 s gaps)")
    print(f"  {gapped.describe()}")

    faded = render_dialogue(lines, library, crossfade_ms=150)
    faded_path = os.path.join(out_dir, "dialogue-crossfade.wav")
    write_wav(faded_path, faded.samples, SAMPLE_RATE)
    print(f"\nWrote {faded_path} ({faded.duration_s:.1f}s, 150 ms crossfades)")
    print(f"  {faded.describe()}")

    print("\nPer-turn report (gapped render):")
    for line in gapped.lines:
        print(
            f"  [{line.voice}] {line.text!r}\n"
            f"    starts {line.start_s:.2f}s, {line.duration_s:.1f}s, "
            f"pitch {line.mean_f0:.0f} Hz (target {line.target_f0:.0f} Hz), "
            f"similarity {line.similarity:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
