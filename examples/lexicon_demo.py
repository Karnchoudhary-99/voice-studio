"""Demo the pronunciation lexicon: the same words, spoken two ways.

Analyses a reference utterance in speaker B's voice into a voice
model, then speaks a sentence full of names and acronyms twice — once
plain, once with a lexicon (SQL -> sequel, Muse -> myooz, GIF -> jif,
New York -> new yawk) — and prints the spoken text, duration and
similarity for each. Spoken audio lands in ``examples/samples/``
(WAV files are gitignored — regenerate any time with this script).

Usage: python examples/lexicon_demo.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from voice_studio.analyze import analyze_reference
from voice_studio.audio import write_wav
from voice_studio.clone import VoiceModel
from voice_studio.lexicon import Lexicon
from voice_studio.synth import SPEAKER_B, synthesize_utterance
from voice_studio.tts import speak

SAMPLE_RATE = 16000

SENTENCE = "I know SQL and Muse. The GIF from New York was great."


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

    lexicon = Lexicon(
        entries={
            "sql": "sequel",
            "muse": "myooz",
            "gif": "jif",
            "new york": "new yawk",
        }
    )
    for label, lex in (("plain", None), ("lexicon", lexicon)):
        result = speak(SENTENCE, model, seed=1, lexicon=lex)
        spoken_path = os.path.join(out_dir, f"spoken-b-lexicon-{label}.wav")
        write_wav(spoken_path, result.samples, SAMPLE_RATE)
        print(f"\n{label} ({len(lexicon.entries) if lex else 0} entries): {result.text!r}")
        print(
            f"  {result.duration_s:.2f}s, {result.n_words} words, "
            f"pitch {result.mean_f0:.0f} Hz, similarity {result.similarity:.3f}"
        )
    print("\nWrote spoken-b-lexicon-plain.wav and spoken-b-lexicon-lexicon.wav.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
