# Voice Cloning Studio — parallel batch baseline

6 speak tasks (~25 words each, voice Alice), same job run twice through
`run_batch` — sequentially (`workers=1`) and on 4 threads (`workers=4`).

| run | wall time | mean similarity |
| --- | ---: | ---: |
| sequential (workers=1) | 1.93 s | 0.943 |
| parallel (workers=4) | 1.48 s | 0.943 |

Speedup: **1.31x**. Results are identical in both runs (same statuses,
same similarities to the last decimal) — parallelism changes only the
wall time, never the output.

The speedup is modest, and that is expected, not a bug: TTS rendering
is mostly Python-level segment planning under the GIL, so threads
overlap only the NumPy-heavy parts. The win grows with batches that
spend time outside the GIL (audio I/O, larger renders) or with more
tasks than cores to hide scheduling latency. The feature's real value
is throughput on long job files, not a 4x claim on a 6-task demo.
