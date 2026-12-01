# Voice Cloning Studio — architecture

How the pieces fit together, for anyone reviewing or extending the
code. The studio is deliberately small: standard library + numpy,
no cloud, no audio dependencies beyond numpy.

## Module map

| Module | Owns |
| --- | --- |
| `audio.py` | WAV loading (8/16/24/32-bit PCM), resampling, framing, silence trim. |
| `features.py` | Frame-level acoustics: mel filterbank, log-mel, MFCC, autocorrelation F0, spectral centroid. First principles on numpy. |
| `embedding.py` | 30-dim L2-normalised speaker embedding (MFCC mean/std, pitch mean/spread, centroid mean/spread, voiced fraction) + cosine similarity. |
| `analyze.py` | `analyze_reference`: load → resample → normalise → trim → features → embedding → portable JSON `SpeakerProfile` (embedding + measurements, no raw audio). |
| `quality.py` | `assess_reference`: verdict (`excellent`/`good`/`usable`/`poor`) with measurements, issues and tips, before a clip is cloned from. |
| `synth.py` | Synthetic voices for tests and demos (harmonic stack + formants, two speakers). No real recordings ship with the repo. |
| `clone.py` | `VoiceModel` from a profile + `clone_voice`: Laroche phase-vocoder pitch shift (formant-preserving), spectral tilt, `clone_utterance` synthesis adaptation. |
| `tts.py` | `speak`: text normalisation, per-letter timed plan with sentence prosody, harmonic-stack rendering, shaped-noise fricatives. Deterministic per seed. |
| `style.py` | Speaking-style presets (happy/excited/sad/angry/calm): pitch, tempo, energy and pause knobs on top of a voice. |
| `prosody.py` | Prosody transfer: borrow a recording's pitch + energy contour for a spoken line. |
| `ssml.py` | SSML-lite markup (`break`, `emphasis`, `prosody`, `say-as`, `s`/`p`) steering delivery inside the text. |
| `lexicon.py` | Pronunciation lexicon: word/phrase → spoken spelling, managed file + one-off overrides. |
| `effects.py` | Post-processing for rendered speech: echo, Schroeder reverb, fades, RMS loudness normalisation. |
| `dialogue.py` | Multi-speaker dialogue: `[voice]`-tagged scripts, gap or crossfade joins, per-turn report. |
| `narration.py` | Long-form narration: multi-chapter documents (`#` title, `##` chapters, `@voice`/`@style`), chapter index + SRT captions + word timings. |
| `library.py` | Voice library: a directory of one JSON file per voice (profile + tags/notes), with search, rename, duplicate detection, export/import, backups, Markdown reports. |
| `morph.py` | Voice morphing: slerp of embeddings + log-domain pitch blend between two profiles. |
| `verify.py` | Speaker verification: EER-calibrated accept/reject threshold + speaker identification against the library. |
| `eval.py` | Quality evaluation: similarity / pitch / brightness / artifacts scoring, gold set, Markdown reports. |
| `batch.py` | Batch processing: JSON job files (`speak`/`clone`/`analyze`/`evaluate`/`verify`/`dialogue`/`narrate`), Markdown + JSON reports. |
| `api.py` | HTTP API: pure request handler, no sockets — every studio operation as a JSON endpoint (`/v1/*`). |
| `server.py` | Thin `http.server` adapter over `api.py`; binds localhost by default. |
| `webui.py` | Browser Web UI: one self-contained HTML page served at `GET /`, an API client like any other. |
| `cli.py` | Command-line entry point (`voice-studio` console script). |
| `__init__.py` | Package docstring + `__version__` (must match `pyproject.toml`). |

## Data flows

**Analyse** — `WAV → audio.load → features → embedding → SpeakerProfile (JSON)`.
The profile is the portable unit: every later stage takes a profile
(or a library voice name), never raw audio.

**Clone** — `base WAV + VoiceModel(profile) → pitch shift + spectral tilt → cloned WAV`.
Cross-seed clone similarity is ~0.70 (same-speaker, different
recording) vs 0.96+ for a direct analysis — cloning reshapes the
waveform, so the number is honestly lower; see `CHANGELOG.md`.

**Speak** — `text + VoiceModel → normalize → plan segments → render → (style / prosody / SSML / lexicon / effects) → WAV`.
Delivery knobs compose in that order: the planner builds the segment
plan, styles/prosody/SSML reshape it, effects post-process the audio.

**Dialogue / narration** — scripts and documents are parsed into
per-turn / per-chapter speak calls, then joined (gap or crossfade for
dialogue; chapter/paragraph gaps for narration). Word timings come
from the same segment plan the audio is rendered from, so SRT
captions end exactly where the last word ends.

**Library** — voices live as JSON files; the API, CLI, batch jobs and
Web UI all read the same directory, so a voice saved in the browser
is immediately speakable from the CLI.

**API** — `server.py` reads the request off the wire and hands it to
`api.VoiceStudioApi`, a pure handler with no socket binding. The
handler is unit-tested in-process (`tests/test_api.py`); the live
server is exercised by `examples/api_demo.py` and `webui_demo.py`.

## Design decisions

- **Local only.** Reference analysis and synthesis run on the user's
  machine; a voice sample never leaves it.
- **Profiles, not audio.** A cloned voice is a small embedding +
  metadata. The library stays light and portable, and sharing a
  voice shares no recording.
- **One dependency.** numpy is the only runtime dependency
  (`pip install voice-studio` needs nothing else). Everything else
  is stdlib, including the HTTP server.
- **Deterministic demos.** Every demo and test voice is synthetic
  (see `synth.py`) and every render takes a seed, so baselines in
  `docs/*-baseline.md` reproduce exactly.
- **Honest numbers.** Measured baselines live next to the code in
  `docs/`, and the limits they expose are written up in
  `CHANGELOG.md` and the README's "Honest limitations" section
  rather than smoothed over.
- **Auth at the edge, not in the routes.** A configured API token
  is checked once, before routing, so an unauthenticated caller
  gets 401 without learning which routes exist; `GET /` and
  `GET /health` stay public (the page is how a human reaches the
  token box, the probe is how a load balancer checks liveness).
  The token never appears in logs or error bodies, and comparison
  uses `hmac.compare_digest`.

## Tests and demos

- `tests/` — 617 pytest tests (unit + API handler + CLI + Web UI),
  run with `pytest -q` after `python examples/make_samples.py`
  (the sample WAVs are generated, not committed).
- `examples/*_demo.py` — one runnable demo per feature, each with a
  measured baseline in `docs/`. CI runs every demo after the tests.
- `examples/make_samples.py` — regenerates the synthetic sample
  WAVs the tests and demos read.
