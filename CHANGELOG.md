# Changelog

All notable changes to Voice Cloning Studio. The project is
pre-1.0: the list below is the 0.1.0 development history, grouped
by feature rather than by day.

## Unreleased (0.1.0)

### Added

- Reference voice analysis: 30-dimensional speaker embedding
  (MFCC timbre, pitch, brightness, voiced fraction) from a short
  WAV clip, with portable JSON speaker profiles.
- Few-shot voice cloning: phase-vocoder pitch shift with
  formant preservation and spectral timbre matching.
- Text-to-speech synthesis: harmonic-stack rendering with
  sentence prosody (declarative fall, question rise, pauses).
- Voice library: JSON store with search, tags, rename, duplicate
  detection, export/import (single + packs), timestamped backups,
  and Markdown reports.
- Quality evaluation: similarity / pitch / brightness / artifacts
  scoring with a gold set and Markdown reports.
- Multi-reference profiles: average several clips, with spectral
  gating denoise and RMS levelling.
- HTTP API: stdlib-only JSON server (`voice-studio serve`) —
  voices, analyze, compare, clone, speak, evaluate, verify.
- Batch processing: job files for speak/clone/analyze/evaluate/
  verify with Markdown + JSON reports.
- Speaker verification: EER-calibrated accept/reject threshold
  (0.0% EER at 0.847 on synthetic speakers).
- Voice morphing: spherical-interpolation blends between two
  profiles, speakable immediately.
- Speaker identification: rank a clip against every library voice.
- Reference quality assessment: score a recording before cloning
  (`voice-studio quality`, in `analyze` output and in
  `POST /v1/analyze`) — verdict, measurements, issues, tips.
- Docker image + compose file for the API server; packaging
  metadata (PyPI-ready: readme, license, classifiers, URLs).

### Measured

- Same-speaker similarity 0.96+, cross-speaker 0.60–0.74.
- Gold set 4/4 passed; mean similarity 0.907, mean overall 0.880
  after formant-preserving pitch shift (was 0.854 / 0.843).
- Three noisy clips averaged + denoised score 0.92 vs the clean
  profile (single noisy clip 0.86).
- Verification EER 0.0% at threshold 0.847 (genuine 0.990–0.999,
  impostor 0.620–0.704).
- Clean 3 s reference scores `excellent` on the quality check;
  heavy noise (RMS 0.12) drops it to `usable` at SNR 4 dB.

### Honest limitations

- Cloning reshapes the waveform, so cross-seed clone similarity
  is ~0.70 (same-speaker different recording) vs 0.96+ for a
  direct analysis.
- Single-seed variance: on one seed the legacy pitch shift beats
  the formant-preserving one; the 5-seed mean and the gold set
  favour preservation.
- Brightness errors run negative by construction (the model
  centroid target includes reference pause noise).
- The studio synthesises voices from first principles (harmonic
  stack + formants); it is a few-shot cloning demo, not a neural
  TTS engine, and its output will not fool a human listener the
  way a real neural voice would.
