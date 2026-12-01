"""Demo parallel batch execution, end to end.

Builds two synthetic reference voices, writes a job file with six
speak tasks, and runs the same job twice — once sequentially
(``workers=1``) and once on four threads (``workers=4``) — printing
both durations and the speedup. Both runs must produce the same
results (same statuses, same similarities); only the wall time differs.

Usage: python examples/parallel_batch_demo.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from voice_studio.analyze import analyze_reference
from voice_studio.audio import write_wav
from voice_studio.batch import load_job_file, run_batch
from voice_studio.library import VoiceLibrary
from voice_studio.synth import SPEAKER_A, SPEAKER_B, synthesize_utterance

SAMPLE_RATE = 16000

TEXTS = [
    "The red planet turns slowly beneath a pale morning sky, and the first crew wakes to dust on the windows.",
    "Every rover carries a small garden now, basil and tomatoes growing under lamps that never quite go out.",
    "The old engineer counts the days by the hum of the air recyclers, and by the letters that arrive late.",
    "Somewhere below the ice cap, a drill bites into rock that has not seen sunlight for a billion years.",
    "The children of the colony learn to run in low gravity, and to land softly, the way the dust does.",
    "When the storm comes, the whole dome goes quiet, and everyone listens to the wind testing the walls.",
]


def main_demo() -> int:
    with tempfile.TemporaryDirectory(prefix="voice-studio-parallel-demo-") as tmp:
        library = VoiceLibrary(os.path.join(tmp, "library"))
        for spec, seed, name in ((SPEAKER_A, 1, "Alice"), (SPEAKER_B, 1, "Bob")):
            path = os.path.join(tmp, f"{name.lower()}.wav")
            samples = synthesize_utterance(spec, duration_s=3.0, seed=seed, sample_rate=SAMPLE_RATE)
            write_wav(path, samples, SAMPLE_RATE)
            library.add(analyze_reference(path, name=name).profile)

        jobs = {
            "version": 1,
            "out_dir": "out",
            "defaults": {"voice": "Alice"},
            "jobs": [
                {"type": "speak", "text": text, "out": f"task-{i}.wav"}
                for i, text in enumerate(TEXTS)
            ],
        }
        jobs_path = os.path.join(tmp, "jobs.json")
        with open(jobs_path, "w", encoding="utf-8") as handle:
            json.dump(jobs, handle, indent=2)

        runs = {}
        for label, workers in (("sequential (workers=1)", 1), ("parallel (workers=4)", 4)):
            started = time.monotonic()
            result = run_batch(load_job_file(jobs_path), library, workers=workers)
            runs[label] = (time.monotonic() - started, result)
            assert result.passed, f"{label}: batch failed"

        seq_time, seq_result = runs["sequential (workers=1)"]
        par_time, par_result = runs["parallel (workers=4)"]
        for seq, par in zip(seq_result.results, par_result.results):
            assert seq.status == par.status == "ok"
            assert abs(seq.measurements["similarity"] - par.measurements["similarity"]) < 1e-9

        print(f"Tasks: {len(TEXTS)} speak tasks (Alice, ~25 words each)")
        print(f"Sequential: {seq_time:.2f}s")
        print(f"Parallel (4 workers): {par_time:.2f}s")
        print(f"Speedup: {seq_time / par_time:.2f}x")
        print(
            f"Mean similarity: {sum(r.measurements['similarity'] for r in seq_result.results) / len(TEXTS):.3f} (identical in both runs)"
        )
        return 0


if __name__ == "__main__":
    raise SystemExit(main_demo())
