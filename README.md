# Voice Cloning Studio

Few-shot text-to-speech voice cloning — clone a voice from a short
reference recording, then speak any text in that voice.

> **Status:** in progress (project #41 of the portfolio program).

## Roadmap

- [x] Project scaffold (README roadmap, license, gitignore, CI)
- [x] Reference voice analysis (speaker embedding from a short clip)
- [x] Few-shot voice cloning (adapt a base TTS voice to the reference)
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

## Voice cloning

```bash
# Clone a base recording toward a saved speaker profile.
voice-studio clone bob.json base.wav --out cloned.wav

# Run the full demo on the synthetic speakers:
python examples/clone_demo.py
```

Cloning reshapes a base recording toward the reference voice in two
steps: a phase-vocoder pitch shift moves the pitch to the model's
mean F0 (clamped to a 0.5–2.0 ratio), then a spectral tilt moves the
brightness toward the model's spectral centroid. A `VoiceModel` is
the clonable form of a profile — target pitch, brightness and timbre
stats decoded from the embedding — and it round-trips through JSON
without the audio. There is also a synthesis-side path
(`clone_utterance`): adapt a synthetic speaker's pitch and formants
to the model, which is what text-to-speech will drive.

Measured on the synthetic speakers (clone A toward B, target 190 Hz):

| Path | Pitch | Similarity to B |
| --- | --- | --- |
| Base utterance (A) | 111 Hz | 0.679 |
| Waveform clone (`clone_voice`) | 189 Hz | 0.888 |
| Synthesis clone (`clone_utterance`) | 177 Hz | 0.950 |

Two things the build caught, worth knowing if you extend it: the
time-stretch frame count and the stretch factor were both inverted
in the first version (pitch moved by 1/ratio), and the 25 ms pitch
tracker cannot read F0 below ~100 Hz — the Hann window kills the
autocorrelation at a two-period lag — so clone measurements use
50 ms frames for pitch.

## Honest limitations

- This is a studio prototype, not a production TTS engine: the
  synthesis pipeline is built from first principles (signal
  processing + a small learned model), so quality will not match
  commercial voice-cloning services.
- Voice cloning can be misused for impersonation. The studio is
  for the user's own voice and consented recordings only.

## License

MIT
