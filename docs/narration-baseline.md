# Voice Cloning Studio — narration baseline

A two-chapter Mars log — Alice (speaker A, target 112 Hz) narrates
the arrival in a calm style, Bob (speaker B, target 190 Hz) takes
the storm chapter excited — from
`python examples/narration_demo.py`:

| chapter | voice | style | starts | duration | words | mean pitch | similarity |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Chapter One: Arrival | alice | calm | 0.00 s | 18.7 s | 34 | 102 Hz | 0.926 |
| Chapter Two: The Storm | bob | excited | 19.69 s | 8.1 s | 23 | 192 Hz | 0.944 |

Whole narration: 57 words, 27.8 s (18.7 s + 1.0 s chapter gap +
8.1 s), mean similarity 0.931. The demo also writes the chapter
index (`examples/samples/narration-index.json`) and 5 SRT caption
entries (`examples/samples/narration.srt`) — one per sentence, with
the first entry running 00:00:00,000 --> 00:00:03,111 for "the dome
lights came on at dawn."

Each chapter stays in its own voice: Alice's calm chapter reads
102 Hz against her 112 Hz target (the calm style lowers pitch, as
designed), Bob's excited chapter reads 192 Hz against his 190 Hz
target, and neither chapter drops below 0.92 similarity. Chapter
start times land where the join math says they should — Bob starts
at 19.69 s, which is Alice's 18.7 s plus the 1.0 s chapter gap, and
the second paragraph of chapter one starts 0.6 s after the first
ends. Word timings come from the same segment plan the audio is
rendered from, so the first caption ends exactly where the first
sentence's last word ends.

## API, batch and Web UI (2026-12-01)

Narration is also available through the API, batch jobs and the
browser page — the same render, no second implementation:

- `POST /v1/narrate` takes the document plus optional `seed`,
  `chapter_gap_s` / `paragraph_gap_s`, `default_voice` and an `srt`
  flag, and returns the joined WAV, the per-chapter report and the
  SRT captions when asked. Measured on the API demo document
  (`examples/api_demo.py`): 2 chapters, 16 words, 7.8 s, Alice calm
  3.6 s at similarity 0.93, Bob excited 3.2 s at 0.95, mean
  similarity 0.942, 2 SRT entries.
- A batch `narrate` task takes `document` inline or `document_file`,
  writes the WAV to `out` and captions to `srt_out` when given, with
  the same gap/seed/default-voice options. Measured on the same
  document: identical 7.8 s render, mean similarity 0.942.
- The Web UI's section 7 posts the document to `/v1/narrate` and
  offers the WAV and an SRT download alongside the chapter report.

The API and batch renders agree exactly (same document, same seed,
same 7.8 s, same 0.942 mean similarity), because both call
`render_narration` with the same arguments.
