# Voice Cloning Studio — evaluation report

4/4 cases passed, mean similarity 0.854, mean pitch error 0.95 semitones, mean overall 0.843

| case | kind | similarity | pitch error | brightness error | clipping | overall | verdict | pass |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| clone-a-as-b | clone | 0.914 | +0.05 st | -26.5% | 0.0% | 0.915 | excellent | yes |
| clone-b-as-a | clone | 0.679 | +0.59 st | -13.7% | 0.0% | 0.795 | good | yes |
| speak-b-statement | speak | 0.922 | -1.32 st | -29.6% | 0.0% | 0.861 | excellent | yes |
| speak-a-question | speak | 0.902 | +1.84 st | -49.6% | 0.0% | 0.800 | good | yes |

Thresholds: similarity >= 0.80, pitch error <= 2 semitones, clipping <= 1%.
