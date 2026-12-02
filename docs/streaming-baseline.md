# Voice Cloning Studio — streaming synthesis baseline

Measured by `python examples/stream_demo.py` on synthetic speaker B
(passage: 308 chars, 2 chunks).

| path | wall time | audio | similarity |
| --- | ---: | ---: | ---: |
| whole render (`speak`) | 0.82s | 29.85s | 0.943 |
| first streamed chunk | 0.39s | 14.12s | 0.945 |
| streamed, assembled | 0.70s | 29.79s | 0.942 |

The first chunk lands well before the whole passage is rendered, so playback can start while later sentences are still synthesising; the assembled streamed audio matches the whole render's duration and similarity, because each chunk is the same sentence-level plan rendered with the same voice.
