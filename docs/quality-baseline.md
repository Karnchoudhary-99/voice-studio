# Voice Cloning Studio — reference quality baseline

Measured by `python examples/quality_demo.py` on synthetic speaker A
(3 s reference, seed 1) and deliberately degraded copies of it.

| clip | verdict | voiced | SNR | clipped | issues |
| --- | --- | ---: | ---: | ---: | --- |
| clean 3 s | excellent | 3.0s (100%) | 24 dB | 0.0% | none |
| noisy (RMS 0.05) | good | 3.0s (100%) | 10 dB | 0.0% | noticeable background noise (SNR 10 dB) |
| very noisy (RMS 0.12) | usable | 3.0s (100%) | 4 dB | 0.0% | very noisy (SNR 4 dB) |
| clipped (x3) | good | 3.0s (100%) | 23 dB | 3.7% | 3.7% of samples are clipped |
| too short (0.5 s) | poor | 0.5s (100%) | 25 dB | 0.0% | only 0.5s of usable speech (minimum 1s) |
| mostly silence | good | 3.0s (43%) | — | 0.0% | much of the clip is silence (43% speech) |
| very quiet (x0.02) | good | 3.0s (100%) | 24 dB | 0.0% | very quiet recording (RMS 0.0027) |
| silence | poor | 0.0s (0%) | — | 0.0% | only 0.0s of usable speech (minimum 1s); only 0% of the clip is speech; recording is silent |

A clean 3 s reference scores `excellent`; every degradation
moves the verdict down and names the fix — that is the point
of the check: catch a bad recording before cloning from it.
