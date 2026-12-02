"""Demo batch processing, end to end.

Builds two synthetic reference voices, writes a job file with one
task of each type (speak, clone, analyze, evaluate, identify, matrix,
quality), runs it through the ``voice-studio batch`` CLI into a temp
directory, and prints the Markdown report — nothing is left behind.

Usage: python examples/batch_demo.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from voice_studio.analyze import analyze_reference
from voice_studio.audio import write_wav
from voice_studio.cli import main
from voice_studio.library import VoiceLibrary
from voice_studio.synth import SPEAKER_A, SPEAKER_B, synthesize_utterance

SAMPLE_RATE = 16000


def _reference(tmp: str, spec, seed: int, name: str) -> str:
    path = os.path.join(tmp, f"{name.lower()}.wav")
    samples = synthesize_utterance(spec, duration_s=3.0, seed=seed, sample_rate=SAMPLE_RATE)
    write_wav(path, samples, SAMPLE_RATE)
    return path


def main_demo() -> int:
    with tempfile.TemporaryDirectory(prefix="voice-studio-batch-demo-") as tmp:
        library = VoiceLibrary(os.path.join(tmp, "library"))
        alice_wav = _reference(tmp, SPEAKER_A, 1, "Alice")
        bob_wav = _reference(tmp, SPEAKER_B, 1, "Bob")
        library.add(analyze_reference(alice_wav, name="Alice").profile)
        library.add(analyze_reference(bob_wav, name="Bob").profile)
        base_wav = _reference(tmp, SPEAKER_A, 2, "Base")

        jobs = {
            "version": 1,
            "out_dir": "out",
            "defaults": {"voice": "Alice"},
            "jobs": [
                {"type": "speak", "text": "Hello, Mars.", "out": "hello.wav"},
                {"type": "speak", "voice": "Bob", "text": "Good evening.", "out": "bob.wav"},
                {"type": "clone", "wav": base_wav, "out": "cloned.wav"},
                {
                    "type": "analyze",
                    "wav": [alice_wav, base_wav],
                    "name": "Alice-2refs",
                    "out": "alice-2refs.json",
                },
                {"type": "evaluate", "wav": base_wav, "out": "eval.md"},
                {"type": "identify", "wav": base_wav, "out": "identify.md"},
                {
                    "type": "matrix",
                    "out": "matrix.md",
                    "json_out": "matrix.json",
                },
                {"type": "quality", "wav": alice_wav, "out": "quality.md"},
            ],
        }
        jobs_path = os.path.join(tmp, "jobs.json")
        with open(jobs_path, "w", encoding="utf-8") as handle:
            json.dump(jobs, handle, indent=2)

        code = main(
            [
                "--library",
                os.path.join(tmp, "library"),
                "batch",
                jobs_path,
                "--report",
                os.path.join(tmp, "report.md"),
            ]
        )
        print()
        with open(os.path.join(tmp, "report.md"), encoding="utf-8") as handle:
            print(handle.read())
        return code


if __name__ == "__main__":
    raise SystemExit(main_demo())
