# Voice Cloning Studio — voice activity detection baseline

Measured by `python examples/vad_demo.py` on synthetic speaker A
(3 s reference, seed 1) and deliberately awkward copies of it.

| clip | segments | speech | ratio | segment times (s) |
| --- | ---: | ---: | ---: | --- |
| clean 3 s | 1 | 3.00s | 100% | 0.00-3.00 |
| padded (1 s silence each side) | 1 | 3.03s | 61% | 0.99-4.02 |
| two utterances, 0.6 s gap | 2 | 5.02s | 90% | 0.00-3.02, 3.59-5.60 |
| noisy (RMS 0.02) | 1 | 3.01s | 60% | 0.99-4.00 |
| silence | 0 | 0.00s | 0% | — |

The padded clip finds the one utterance inside the silence,
the two-utterance clip splits on the 0.6 s gap (the 250 ms
hangover only bridges shorter pauses), and steady noise does
not invent speech in the silence. `--extract` keeps just the
speech: the padded clip shrinks from 5.0 s to just over
3.0 s of utterance plus the 50 ms of padding kept per segment edge.
