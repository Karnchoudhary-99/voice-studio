# Changelog

All notable changes to Voice Cloning Studio. The project is
pre-1.0: the list below is the 0.1.0 development history, grouped
by feature rather than by day.

## 0.1.0 — 2026-12-03

First public release. 802 tests green, CI green. All 36 roadmap items
complete: reference analysis, few-shot cloning, TTS synthesis, voice
library, quality evaluation, multi-reference profiles, HTTP API,
batch processing, streaming, parallel batch, portable voice bundles,
interactive REPL, speaker verification, morphing, identification,
reference quality, VAD, speaking styles, Web UI, prosody transfer,
SSML-lite, pronunciation lexicon, audio effects, multi-speaker
dialogue, long-form narration, packaging, token auth, rate limiting,
evaluation history, persistent configuration.

### Added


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
- Speaking styles: happy / excited / sad / angry / calm presets
  (pitch, tempo, energy, pauses) for `speak`, the API, batch jobs
  and the Web UI — delivery only, the voice never changes.
- Prosody transfer: borrow a recording's pitch + energy contour
  for a spoken line (`speak --prosody`, `POST /v1/speak`).
- SSML-lite markup: `<break>`, `<emphasis>`, `<prosody>`,
  `<say-as>`, `<s>` / `<p>` steering delivery inside the text.
- Pronunciation lexicon: word/phrase -> spoken spelling
  (`voice-studio lexicon`, `POST /v1/speak` `"lexicon"`, batch).
- Audio effects: echo, Schroeder reverb, fades and RMS loudness
  normalisation for rendered speech, as a post-processing chain.
- Multi-speaker dialogue: `[voice]`-tagged scripts in library
  voices, gap or 150 ms crossfade joins, per-turn report
  (`voice-studio dialogue`, `POST /v1/dialogue`, batch, Web UI
  section 6).
- Long-form narration: multi-chapter documents (`#` title,
  `##` chapters, `@voice` / `@style`) with chapter index, word
  timings and SRT captions (`voice-studio narrate`,
  `POST /v1/narrate`, batch, Web UI section 7).
- Evaluation history: `eval --record` appends each gold-set run
  (JSONL, `~/.voice-studio/eval-history.jsonl`) and
  `voice-studio eval-history` shows the trend with regression
  warnings (similarity/overall drops, pitch growth, pass → fail
  flips); the two-seed baseline shows the clone-b-as-a case is
  seed-sensitive (0.860 at seed 0, 0.561 at seed 1).
- Parallel batch execution: job files take a `"workers"` key
  (1–16, default 1) and `voice-studio batch` takes `--workers N`;
  independent tasks run on a thread pool with results in task order
  (identical output to a sequential run). Measured 1.31x on a
  6-task speak job (1.93 s → 1.48 s); TTS is largely GIL-bound,
  so the gain is modest on short jobs.
- Portable voice bundles: `voice-studio bundle export NAME --out
  FILE [--reference WAV ...]` writes one voice as a `.voice` ZIP
  (profile + tags + notes + optional reference WAVs, SHA-256
  checksum over the profile); `voice-studio bundle import FILE`
  validates and adds it. Round trip is lossless (embedding
  similarity 1.000); a tampered profile is refused by checksum.
- Interactive REPL: `voice-studio repl` — one command per line
  (`help`, `list`, `analyze`, `speak`, `clone`, `compare`, `quit`);
  spoken and cloned audio lands in `repl-out/`, and bad input comes
  back as an `error:` line instead of killing the session.
- API token authentication: `voice-studio serve --token SECRET`
  (or `--token-file FILE`, or the `VOICE_STUDIO_TOKEN` environment
  variable) requires `Authorization: Bearer <token>` on every
  `/v1/*` route — 401 `{"error": "unauthorized"}` otherwise, checked
  before routing so unauthenticated callers cannot probe routes.
  Tokens compare with `hmac.compare_digest`. `GET /` (Web UI) and
  `GET /health` stay public; the Web UI has a token box (session
  storage, this tab only) so the browser keeps working against a
  locked server.
- API rate limiting: every `/v1/*` route is capped at 120 requests
  per minute per key by default (`--rate-limit N` /
  `VOICE_STUDIO_RATE_LIMIT`, 0 disables) — per Bearer token when
  one is presented, else per client address. Over budget the API
  answers 429 `{"error": "rate_limited", "retry_after": N}` with a
  `Retry-After` header (rounded up, so waiting it out guarantees a
  fresh 60-second window); the auth check still runs first, so a bad
  token gets 401 even when the budget is spent. `GET /` (Web UI) and
  `GET /health` are exempt. Thread-safe fixed-window limiter
  (`src/voice_studio/ratelimit.py`, injectable clock for tests).
- Streaming synthesis: long text renders sentence by sentence
  (`src/voice_studio/stream.py` — `iter_speech_chunks` /
  `speak_streamed`, `voice-studio speak --stream`). Chunks are whole
  sentences capped at 240 characters, each with its own deterministic
  seed (`seed + chunk index`) and pitch contour, so the first chunk
  lands before the whole passage renders and the assembled audio
  matches `speak` (baseline: first chunk after 0.39 s vs 0.82 s whole
  render, 29.79 s vs 29.85 s audio, similarity 0.942 vs 0.943).
  Effects and SSML are not supported while streaming.
- Voice similarity matrix: every library voice compared against
  every other (`src/voice_studio/matrix.py` — `similarity_matrix` /
  `nearest_neighbours` / `find_clusters`, `voice-studio matrix`,
  `GET /v1/voices/matrix?threshold=0.95`). Reports the full table,
  each voice's nearest neighbours, and duplicate clusters via
  union-find; baseline: alice ~ alice-twin 0.980, one cluster,
  mean similarity 0.792. The server adapter now parses the query
  string into `Request.query` — previously it was dropped, so a
  `?threshold=` on a live server would have been silently ignored.
- Text normalisation expansion (`src/voice_studio/normalize.py` —
  `expand_spoken_forms`, wired into `normalize_text`): amounts
  (`$12.50` → `twelve dollars fifty cents`, also £/€/₹), dates
  (`Dec 3, 2026`, `3 Dec 2026`, `2026-12-02` → `december third
  twenty twenty six`), times (`3:45 pm` → `three forty five p m`),
  ordinals (`21st` → `twenty first`), years (`2026` → `twenty
  twenty six`), comma-grouped numbers (`1,234`), and abbreviations
  (`Dr.` → `doctor`, `e.g.` → `for example`). Bare numbers keep the
  historic per-digit reading (`911` → `nineoneone`); ambiguous
  forms (slash dates, `st.`) are left alone rather than guessed.
  Two real bugs found by tests: the year 2000 read as "twenty
  hundred", and a currency amount before a sentence period
  (`$12.50.`) never matched — both fixed, with regression tests.
- Batch jobs gain three task types (`src/voice_studio/batch.py`):
  `identify` ranks a clip against the whole library (fails when no
  voice clears the threshold, default 0.85; `top_n` caps the
  ranking, `out` writes the Markdown ranking); `matrix` writes the
  full library similarity table as Markdown (`out`) and JSON
  (`json_out`); `quality` scores a reference before cloning and
  fails the batch when the verdict is `poor`. The batch demo now
  runs one task of each new type.
- Streaming synthesis over HTTP (`POST /v1/speak/stream`,
  `src/voice_studio/api.py` + `src/voice_studio/server.py`): the
  same sentence-sized chunks as `iter_speech_chunks`, delivered as
  NDJSON events (`chunk` per sentence with base64 WAV, then `done`
  with totals) over chunked transfer encoding — the first chunk
  reaches the client before the last sentence renders. The pure
  handler gains a lazy `Response.stream`; the server adapter frames
  and flushes each chunk as it arrives. Bad requests still fail
  with a 400 before streaming starts (the text is normalised up
  front), and auth (401) / rate limiting (429) run before any audio
  is rendered. SSML and effects are refused while streaming.
- Speaker identification over HTTP (`POST /v1/identify`): an
  uploaded clip ranked against every library voice (`best`,
  `ranked`, `identified`, threshold default 0.85, `top_n` caps the
  ranking). The API demo and the live curl tour (`examples/api.sh`)
  now exercise both new endpoints; the tour was verified against a
  real server (streamed 1 chunk, 14.7 s; identified alice at 1.0).
- Web UI: single self-contained page at `GET /` — analyse,
  library, speak (styles, SSML, lexicon, effects), clone, verify,
  dialogue, narration; no build step, no CDN, no external
  dependencies.
- Architecture guide (`docs/architecture.md`): module map, data
  flows and design decisions for reviewers.
- Persistent configuration (`src/voice_studio/config.py` —
  `voice-studio config list/get/set/unset/path`, file at
  `~/.voice-studio/config.json` or `VOICE_STUDIO_CONFIG`): remembers
  the default voice/style/lexicon for `speak` (and the default voice
  for `clone`), the library/lexicon/history paths, and `serve`
  host/port/token-file/rate-limit plus `batch` workers. Precedence
  is always flag > environment > config > built-in; the token itself
  is never stored, only the `token_file` path. A malformed file
  fails loudly (exit 2) instead of being silently ignored. A real
  bug found by tests: `config set` on an integer key reported "must
  be an integer" instead of "cannot be cleared" for `none` — fixed,
  with a regression test.
- Packaging: the source distribution now ships the changelog,
  the `docs/` guides and baselines and the `examples/` demos
  (via `MANIFEST.in`), and CI builds and inspects the sdist
  alongside the wheel.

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
- Speaking styles stay in the cloned voice: similarity 0.908–0.943
  across all six styles, while duration spans 4.79–8.80 s and
  pitch 169–226 Hz (speaker B, target 190 Hz).
- Prosody transfer reshapes the melody without moving the voice:
  a rising source reads 151 Hz first half / 237 Hz second half
  (neutral 180 / 202 Hz), mean pitch 190 → 191 Hz, similarity
  0.943 → 0.900.
- SSML-lite steers delivery without losing the voice: similarity
  never below 0.86 across all nine markup cases; `<break
  time="1s"/>` adds 0.94 s; `+4st` reads at 224 Hz as designed.
- Lexicon rewrites before the planner: `SQL -> sequel`,
  `Muse -> myooz`, `GIF -> jif`, `New York -> new yawk`;
  similarity 0.931 vs 0.921 plain.
- Effects cost no likeness on the synthetic voice: similarity
  0.92–0.96 across plain / echo / reverb / fade+loudness /
  full chain; echo is the only effect that changes duration
  (+0.75 s tail).
- Dialogue: 3 turns, 21 words, 11.2 s with 0.4 s gaps
  (10.1 s with crossfades), mean similarity 0.921; no turn
  below 0.90.
- Narration: 2 chapters, 57 words, 27.8 s, mean similarity
  0.931; API and batch renders agree exactly (7.8 s, 0.942 on
  the 16-word API document, 2 SRT entries).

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
