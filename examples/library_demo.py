"""Demo the voice library, end to end.

Builds two synthetic reference voices (speakers A and B), adds them
to a throwaway library, then exercises search, similarity, export,
pack round-trip, and removal — printing each step. The library lives
in a temp directory, so nothing is left behind.

Usage: python examples/library_demo.py
"""

from __future__ import annotations

import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from voice_studio.analyze import analyze_reference
from voice_studio.audio import write_wav
from voice_studio.library import VoiceLibrary, describe_entry
from voice_studio.synth import SPEAKER_A, SPEAKER_B, synthesize_utterance

SAMPLE_RATE = 16000


def _profile(samples_dir: str, spec, seed: int, name: str, tags: list[str]):
    path = os.path.join(samples_dir, f"{name}.wav")
    samples = synthesize_utterance(spec, duration_s=3.0, seed=seed, sample_rate=SAMPLE_RATE)
    write_wav(path, samples, SAMPLE_RATE)
    return analyze_reference(path, name=name).profile, tags


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="voice-studio-demo-") as tmp:
        samples_dir = os.path.join(tmp, "samples")
        os.makedirs(samples_dir)
        library = VoiceLibrary(os.path.join(tmp, "library"))

        for spec, seed, name, tags in [
            (SPEAKER_A, 1, "Alice", ["narrator", "warm"]),
            (SPEAKER_B, 1, "Bob", ["announcer"]),
        ]:
            profile, voice_tags = _profile(samples_dir, spec, seed, name, tags)
            entry = library.add(profile, tags=voice_tags, notes=f"Demo voice {name}")
            print(f"Added: {describe_entry(entry)}")

        print(f"\nLibrary holds {len(library)} voices: {', '.join(library.names())}")
        print(f"Search 'narrator': {[e.name for e in library.search('narrator')]}")

        alice = library.get("Alice").profile
        print(f"Voices similar to Alice: {library.find_similar(alice)}")

        pack_path = os.path.join(tmp, "voices-pack.json")
        library.export_pack(pack_path)
        print(f"Exported pack to {pack_path}")

        library.remove("Bob")
        print(f"After removing Bob: {library.names()}")
        imported = library.import_pack(pack_path, overwrite=True)
        print(f"Re-imported pack: {imported} — library back to {library.names()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
