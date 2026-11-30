# Voice Cloning Studio — pronunciation-lexicon baseline

The same sentence in speaker B's voice (target 190 Hz), once plain
and once with a four-entry lexicon — from
`python examples/lexicon_demo.py`:

| run | spoken text | duration | pitch | similarity to B |
| --- | --- | ---: | ---: | ---: |
| plain | i know sql and muse. the gif from new york was great. | 5.19 s | 175 Hz | 0.921 |
| lexicon | i know sequel and myooz. the jif from new yawk was great. | 5.66 s | 176 Hz | 0.931 |

The lexicon (``SQL -> sequel``, ``Muse -> myooz``, ``GIF -> jif``,
``New York -> new yawk``) rewrites the words before the planner sees
them: the spoken text is the substituted spelling, the audio is
longer because the replacements have more letters, and the voice is
unchanged (similarity 0.931 vs 0.921). Substitution is
case-insensitive, word-boundary matched (``SQL`` never fires inside
``MySQL``) and longest-phrase-first (``New York`` beats ``York``).
See `src/voice_studio/lexicon.py` for the file format and validation
rules, and `README.md` for the CLI, API and batch wiring.
