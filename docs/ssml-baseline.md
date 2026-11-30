# Voice Cloning Studio — SSML-lite baseline

Each tag steers delivery inside the text itself, in speaker B's voice
(target 190 Hz) — from `python examples/ssml_demo.py`:

| case | duration | mean pitch | similarity to B |
| --- | ---: | ---: | ---: |
| plain | 2.36 s | 177 Hz | 0.905 |
| 1s break | 3.30 s | 178 Hz | 0.869 |
| strong break | 3.30 s | 178 Hz | 0.869 |
| fast prosody | 1.74 s | 178 Hz | 0.921 |
| slow prosody | 2.72 s | 178 Hz | 0.923 |
| high pitch (+4st) | 1.95 s | 224 Hz | 0.866 |
| emphasis | 1.21 s | 187 Hz | 0.920 |
| digits (say-as) | 2.68 s | 176 Hz | 0.935 |
| paragraphs | 4.98 s | 177 Hz | 0.889 |

What the numbers show:

- A `<break time="1s"/>` adds 0.94 s to the read (the 1 s pause
  replaces the 0.06 s word gap it sits on); `strength="strong"` is
  the same 1.0 s, by definition.
- Prosody rate moves duration without moving pitch: fast 1.74 s vs
  slow 2.72 s on the same sentence, both at 178 Hz.
- Prosody pitch moves pitch without moving the voice: `+4st` reads
  at 224 Hz (177 Hz × 2^(4/12) = 223 Hz, as designed) and similarity
  stays 0.866.
- Emphasis is relative loudness — `speak()` peak-normalises the whole
  clip, so the absolute peak never changes. The emphasised word
  stands out against the rest of its own clip: first-word vs rest
  1.86x marked vs 1.42x plain.
- Similarity never drops below 0.86 across all nine cases: markup
  steers delivery, it does not lose the voice.

Honest limits: only pitch and energy transfer through markup — rhythm
stays the planner's own, and the sentence contour restarts at each
run boundary (a break or a markup change is where it resets). See
`src/voice_studio/ssml.py` for the supported tag set.
