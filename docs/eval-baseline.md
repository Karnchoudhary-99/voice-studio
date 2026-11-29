# Voice Cloning Studio — evaluation report

4/4 cases passed, mean similarity 0.907, mean pitch error 0.93 semitones, mean overall 0.880

| case | kind | similarity | pitch error | brightness error | clipping | overall | verdict | pass |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| clone-a-as-b | clone | 0.945 | +0.03 st | -13.3% | 0.0% | 0.951 | excellent | yes |
| clone-b-as-a | clone | 0.860 | +0.53 st | -0.3% | 0.0% | 0.908 | excellent | yes |
| speak-b-statement | speak | 0.922 | -1.32 st | -29.6% | 0.0% | 0.861 | excellent | yes |
| speak-a-question | speak | 0.902 | +1.84 st | -49.6% | 0.0% | 0.800 | good | yes |

Thresholds: similarity >= 0.80, pitch error <= 2 semitones, clipping <= 1%.
