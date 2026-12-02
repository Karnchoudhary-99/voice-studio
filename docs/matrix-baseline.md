# Voice Similarity Matrix

- Voices: 3
- Pairs compared: 3
- Mean similarity: 0.792
- Closest pair: 'alice' ~ 'alice-twin' at 0.980
- Duplicate threshold: 0.95

| Voice | alice | alice-twin | bob |
| --- | --- | --- | --- |
| alice | 1.000 | 0.980 | 0.679 |
| alice-twin | 0.980 | 1.000 | 0.717 |
| bob | 0.679 | 0.717 | 1.000 |

## Nearest neighbours

- alice: alice-twin (0.980), bob (0.679)
- alice-twin: alice (0.980), bob (0.717)
- bob: alice-twin (0.717), alice (0.679)

## Duplicate clusters

- alice, alice-twin
