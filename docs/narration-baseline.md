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
