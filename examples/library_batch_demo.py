"""Demo batch library operations, end to end.

Builds three synthetic reference voices (two of them the same
speaker under different names), batch-imports them from a directory,
spots the duplicate, prunes it, prints the Markdown report, and
writes a timestamped backup — all inside a temp directory, so
nothing is left behind.

Usage: python examples/library_batch_demo.py
"""

from __future__ import annotations

import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from voice_studio.analyze import analyze_reference
from voice_studio.audio import write_wav
from voice_studio.library import VoiceLibrary
from voice_studio.synth import SPEAKER_A, SPEAKER_B, synthesize_utterance

SAMPLE_RATE = 16000


def _profile(samples_dir: str, spec, seed: int, name: str) -> str:
    path = os.path.join(samples_dir, f"{name}.wav")
    samples = synthesize_utterance(spec, duration_s=3.0, seed=seed, sample_rate=SAMPLE_RATE)
    write_wav(path, samples, SAMPLE_RATE)
    profile = analyze_reference(path, name=name).profile
    profile_path = os.path.join(samples_dir, f"{name}.json")
    profile.save(profile_path)
    return profile_path


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="voice-studio-batch-") as tmp:
        samples_dir = os.path.join(tmp, "incoming")
        os.makedirs(samples_dir)
        for spec, seed, name in [
            (SPEAKER_A, 1, "Alice"),
            (SPEAKER_A, 2, "Alice-2"),
            (SPEAKER_B, 1, "Bob"),
        ]:
            _profile(samples_dir, spec, seed, name)

        library = VoiceLibrary(os.path.join(tmp, "library"))
        result = library.import_dir(samples_dir)
        print(f"Batch import: {result['imported']} imported, {result['skipped']} skipped")
        print(f"Duplicates: {library.find_duplicates(threshold=0.9)}")
        print(f"Pruned: {library.prune_duplicates(threshold=0.9)}")
        print(f"Library now: {library.names()}")
        print()
        print(library.report())
        backup = library.backup(os.path.join(tmp, "backups"))
        print(f"Backup written to {backup}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
