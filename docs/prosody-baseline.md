# Voice Cloning Studio — prosody-transfer baseline

The same sentence in speaker B's voice (target 190 Hz), once with the
planner's own delivery and once with the pitch contour of a source
recording that rises from 150 to 300 Hz — from
`python examples/prosody_demo.py`:

| version | duration | mean pitch | first half | second half | similarity to B |
| --- | ---: | ---: | ---: | ---: | ---: |
| neutral | 6.50 s | 190 Hz | 180 Hz | 202 Hz | 0.943 |
| prosody (rising source) | 6.50 s | 191 Hz | 151 Hz | 237 Hz | 0.900 |

The borrowed contour is clearly audible in the numbers: the prosody
version starts 29 Hz lower and ends 35 Hz higher than the neutral
one, while the mean pitch barely moves (190 → 191 Hz) — the transfer
is relative to the source's median pitch, so it reshapes the melody
without dragging the voice up or down. The voice itself survives:
similarity only drops 0.943 → 0.900.

The neutral version's second half is already higher than its first
(180 → 202 Hz) because the demo sentence ends with a question, which
the planner lifts — the rising source stacks on top of that.

Limits, stated honestly: only pitch and energy transfer — rhythm
(segment durations) is still the planner's own, so a fast source does
not make the output fast. See `src/voice_studio/prosody.py` for the
method and the clipping guards.
