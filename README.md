# Voice Cloning Studio

Few-shot text-to-speech voice cloning — clone a voice from a short
reference recording, then speak any text in that voice.

> **Status:** in progress (project #41 of the portfolio program).

## Roadmap

- [x] Project scaffold (README roadmap, license, gitignore, CI)
- [x] Reference voice analysis (speaker embedding from a short clip)
- [ ] Few-shot voice cloning (adapt a base TTS voice to the reference)
- [ ] Text-to-speech synthesis (speak arbitrary text in the cloned voice)
- [ ] Voice library (save, list, and manage cloned voices)
- [ ] Quality evaluation (similarity scoring vs the reference)
- [ ] CLI + demo

## Design

- The studio never needs the cloud: reference analysis and synthesis
  run locally, so a voice sample never leaves the user's machine.
- Cloning is few-shot by design — a few seconds of reference audio
  should be enough to capture a speaker's timbre and cadence.
- Every cloned voice is stored as a small embedding + metadata, not
  as raw audio, so a voice library stays light and portable.

## Quick start

```bash
pip install -e .
voice-studio --help
```

## Reference analysis

```bash
# Analyse a 3+ second WAV reference clip into a speaker profile.
voice-studio analyze reference.wav --name alice --save alice.json

# Compare two clips: same voice or different voices?
voice-studio compare alice.wav bob.wav
```

Analysis runs entirely offline (stdlib WAV I/O + numpy): the clip is
resampled to 16 kHz, peak-normalised, silence-trimmed, then reduced to
a 30-dimensional speaker embedding — MFCC means/stds (timbre), pitch
mean/spread (intonation), spectral-centroid stats (brightness) and the
voiced fraction — plus a small metadata record. A profile stores the
embedding, not the audio.

Measured on synthetic voices (two speakers, two utterances each):
same-speaker cosine similarity 0.96, cross-speaker 0.60–0.74, so the
`compare` verdict cleanly separates the two. The embedding is
deliberately centred and scaled (see `src/voice_studio/embedding.py`)
because the parts every voice shares would otherwise push every
cosine toward 1.

```bash
# Generate the demo samples (synthetic voices, gitignored WAVs):
python examples/make_samples.py
```

## Honest limitations

- This is a studio prototype, not a production TTS engine: the
  synthesis pipeline is built from first principles (signal
  processing + a small learned model), so quality will not match
  commercial voice-cloning services.
- Voice cloning can be misused for impersonation. The studio is
  for the user's own voice and consented recordings only.

## License

MIT
