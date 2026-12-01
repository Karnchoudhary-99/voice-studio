# Voice Cloning Studio — voice bundle baseline

One synthetic voice (Alice, 3 s reference) exported as a `.voice`
bundle with its reference WAV included, then imported into a fresh
library.

| measurement | value |
| --- | ---: |
| bundle size (profile + 3 s reference WAV) | 90,058 bytes |
| embedding similarity after round trip | 1.000 |
| spoken output, original vs imported voice | identical (63,840 samples each) |
| tampered bundle (profile renamed, manifest kept) | refused: checksum mismatch |

A bundle is lossless by construction — the profile JSON is stored
verbatim and checksum-verified — so the round trip is exact, not
approximate. The checksum is the whole tamper story: editing the
profile after export is caught on import instead of silently loading
a different voice.
