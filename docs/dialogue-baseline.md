# Voice Cloning Studio — dialogue baseline

A three-turn conversation between Alice (speaker A, target 112 Hz)
and Bob (speaker B, target 190 Hz) — from
`python examples/dialogue_demo.py`:

| turn | voice | style | starts | duration | mean pitch | similarity |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1 | alice | neutral | 0.00 s | 3.9 s | 119 Hz | 0.904 |
| 2 | bob | excited | 4.33 s | 2.7 s | 200 Hz | 0.923 |
| 3 | alice | neutral | 7.40 s | 3.8 s | 106 Hz | 0.934 |

Whole dialogue: 21 words, 11.2 s with 0.4 s gaps between turns
(10.1 s with 150 ms crossfades instead — the two joins overlap by
0.15 s each and the 0.8 s of gap silence drops out), mean
similarity 0.921.

Each turn stays in its own voice: Alice's turns read 106–119 Hz
against her 112 Hz target, Bob's excited turn reads 200 Hz against
his 190 Hz target (the excited style lifts pitch, as designed), and
no turn drops below 0.90 similarity. Turn start times land where
the join math says they should — Bob starts at 4.33 s, which is
Alice's 3.9 s plus the 0.4 s gap.
