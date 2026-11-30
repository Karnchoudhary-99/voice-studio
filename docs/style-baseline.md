# Voice Cloning Studio — speaking-style baseline

The same sentence in speaker B's voice (target 190 Hz), once per
style — from `python examples/style_demo.py`:

| style | duration | mean pitch | peak | similarity to B |
| --- | ---: | ---: | ---: | ---: |
| neutral | 6.50 s | 190 Hz | 0.90 | 0.943 |
| happy | 5.49 s | 213 Hz | 0.99 | 0.930 |
| excited | 4.79 s | 226 Hz | 0.99 | 0.908 |
| sad | 8.80 s | 169 Hz | 0.63 | 0.910 |
| angry | 4.91 s | 200 Hz | 0.99 | 0.937 |
| calm | 7.52 s | 179 Hz | 0.72 | 0.932 |

Every style stays in the cloned voice: similarity never drops below
0.90, while duration spans 4.79–8.80 s, pitch 169–226 Hz and peak
0.63–0.99. The knobs behind the numbers (per preset): happy and
excited shift pitch up (+2/+3 semitones) and speed up (1.15x/1.3x
tempo); sad shifts down (−2 semitones), slows to 0.8x tempo and
stretches pauses 1.6x; angry is fast and loud with clipped pauses;
calm is soft, slow and even. See `src/voice_studio/style.py` for the
full preset table.
