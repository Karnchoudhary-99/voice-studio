Two runs of the same pipeline, seeds 0 and 1. The seed-1 run is not a code regression: it differs from seed 0 only in the synthetic reference utterances, and the flagged regression is the known seed-sensitive clone-b-as-a case (0.860 at seed 0, 0.561 at seed 1). The quality gate (`voice-studio eval`) runs seed 0 and passes 4/4.

# Voice Cloning Studio — evaluation history

2 recorded runs (2026-12-01T13:16:44.227913+00:00 -> 2026-12-01T13:16:45.829896+00:00), mean overall declining by -0.038, best 0.880 (seed-0), worst 0.842 (seed-1)

| recorded at | label | cases | mean similarity | mean pitch error | mean overall |
| --- | --- | ---: | ---: | ---: | ---: |
| 2026-12-01T13:16:44.227913+00:00 | seed-0 | 4/4 | 0.907 | 0.93 st | 0.880 |
| 2026-12-01T13:16:45.829896+00:00 | seed-1 | 3/4 | 0.830 | 0.94 st | 0.842 |

## Regressions in the latest run

- mean similarity fell 0.907 -> 0.830 (-0.077)
- mean overall score fell 0.880 -> 0.842 (-0.038)
- case clone-b-as-a flipped pass -> fail
