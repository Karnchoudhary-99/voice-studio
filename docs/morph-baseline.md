# Voice Cloning Studio — voice morphing baseline

Blending speaker A into speaker B on the two synthetic speakers:

| weight | mean pitch (Hz) | similarity to A | similarity to B |
| ---: | ---: | ---: | ---: |
| 0.00 | 117 | 1.000 | 0.646 |
| 0.25 | 134 | 0.976 | 0.795 |
| 0.50 | 153 | 0.907 | 0.907 |
| 0.75 | 175 | 0.795 | 0.976 |
| 1.00 | 201 | 0.646 | 1.000 |

At weight 0.5 the blend is symmetric (0.907 to each parent) and the pitch is the geometric mean of the two parents' pitches.
