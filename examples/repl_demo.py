"""Demo the interactive REPL with a scripted session.

Builds two synthetic reference voices, then plays a canned session
through ``run_repl`` — list, speak, compare, a typo, and quit — and
prints the whole transcript. Nothing is left behind (temp directory).

Usage: python examples/repl_demo.py
"""

from __future__ import annotations

import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from voice_studio.analyze import analyze_reference
from voice_studio.audio import write_wav
from voice_studio.library import VoiceLibrary
from voice_studio.repl import run_repl
from voice_studio.synth import SPEAKER_A, SPEAKER_B, synthesize_utterance

SAMPLE_RATE = 16000


class _ScriptedInput:
    def __init__(self, lines):
        self.lines = list(lines)

    def __call__(self, prompt):
        if not self.lines:
            raise EOFError
        line = self.lines.pop(0)
        print(f"{prompt}{line}")
        return line


def main_demo() -> int:
    with tempfile.TemporaryDirectory(prefix="voice-studio-repl-demo-") as tmp:
        library = VoiceLibrary(os.path.join(tmp, "library"))
        wavs = {}
        for spec, seed, name in ((SPEAKER_A, 1, "Alice"), (SPEAKER_B, 1, "Bob")):
            path = os.path.join(tmp, f"{name.lower()}.wav")
            samples = synthesize_utterance(spec, duration_s=3.0, seed=seed, sample_rate=SAMPLE_RATE)
            write_wav(path, samples, SAMPLE_RATE)
            wavs[name] = path
            library.add(analyze_reference(path, name=name).profile)

        lines = [
            "list",
            "speak Alice Hello from the red planet.",
            f"compare {wavs['Alice']} {wavs['Alice']}",
            f"compare {wavs['Alice']} {wavs['Bob']}",
            "speak Nobody Hello",
            "quit",
        ]
        return run_repl(
            library,
            input_fn=_ScriptedInput(lines),
            out_dir=os.path.join(tmp, "repl-out"),
        )


if __name__ == "__main__":
    raise SystemExit(main_demo())
