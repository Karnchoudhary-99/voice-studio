# Voice Cloning Studio — audio-effects baseline

The same sentence in speaker B's voice (target 190 Hz), once per
effect chain — from `python examples/effects_demo.py`:

| chain | duration | mean pitch | peak | similarity to B |
| --- | ---: | ---: | ---: | ---: |
| plain | 4.29 s | 177 Hz | 0.90 | 0.924 |
| echo | 5.04 s | 176 Hz | 0.99 | 0.938 |
| reverb (mix 0.4, room 0.7) | 4.29 s | 178 Hz | 0.99 | 0.954 |
| fade + loudness (−18 dB) | 4.29 s | 177 Hz | 0.83 | 0.925 |
| full chain (fade, reverb, echo, loudness) | 5.04 s | 176 Hz | 0.95 | 0.955 |

What the numbers say: echo is the only effect that changes
duration — its three decaying repeats add a 0.75 s tail. Reverb
and loudness leave the length alone; loudness lowers the peak to
0.83 because it targets RMS (−18 dBFS), not peak. Similarity stays
0.92–0.96 across every chain — on this synthetic voice the effects
do not cost any likeness (the smeared tail even adds voiced frames,
which is why echo and reverb read slightly higher, not lower). The
honest limit: similarity is measured on the effected audio, so a
heavy effect on a real recording could still move the number — the
demo measures what it measures, and the chain is peak-capped at
0.99 throughout. See `src/voice_studio/effects.py` for the
implementations (Schroeder reverb, feedback echo, linear fades,
RMS loudness) and `README.md` for the CLI, API and batch wiring.
