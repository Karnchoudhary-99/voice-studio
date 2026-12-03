# Voice Cloning Studio

Few-shot text-to-speech voice cloning — clone a voice from a short
reference recording, then speak any text in that voice.

> **Status:** complete (project #41 of the portfolio program) — 802 tests green, CI green.

## Roadmap

- [x] Project scaffold (README roadmap, license, gitignore, CI)
- [x] Reference voice analysis (speaker embedding from a short clip)
- [x] Few-shot voice cloning (adapt a base TTS voice to the reference)
- [x] Text-to-speech synthesis (speak arbitrary text in the cloned voice)
- [x] Voice library (save, list, and manage cloned voices)
- [x] Quality evaluation (similarity scoring vs the reference)
- [x] Evaluation history (record gold-set runs over time, spot regressions)
- [x] CLI + demo
- [x] Multi-reference profiles (average several clips, denoise + level conditioning)
- [x] HTTP API (JSON endpoints + `voice-studio serve`)
- [x] Batch processing (job files: speak/clone/analyze/evaluate, reports)
- [x] Batch identify / matrix / quality tasks (rank a clip, audit the library, gate bad references — each with Markdown reports)
- [x] Streaming synthesis over HTTP (`POST /v1/speak/stream` — NDJSON chunks over chunked transfer encoding) + speaker identification over HTTP (`POST /v1/identify`)
- [x] Parallel batch execution (job-file `workers` / `--workers N`, task-ordered results)
- [x] Portable voice bundles (`.voice` ZIP: profile + references, checksum-verified import)
- [x] Interactive REPL (`voice-studio repl`: list/analyze/speak/clone/compare, scripted + EOF-safe)
- [x] Speaker verification (accept/reject a clip against a profile, EER-calibrated threshold)
- [x] Voice morphing (blend two profiles into a new voice)
- [x] Speaker identification (rank a clip against every library voice)
- [x] Reference quality assessment (score a recording before cloning: verdict, issues, tips)
- [x] Voice activity detection (find the speech segments in a recording, extract speech-only audio)
- [x] Speaking styles (happy/excited/sad/angry/calm delivery: pitch, tempo, energy, pauses)
- [x] Web UI (browser page at `/`: analyse, library, speak, clone, verify — no build step, no CDN)
- [x] Prosody transfer (borrow a recording's pitch + energy contour for a spoken line)
- [x] SSML-lite markup (break, emphasis, prosody, say-as, s/p: steer delivery inside the text)
- [x] Pronunciation lexicon (word/phrase -> spoken spelling, for names, acronyms and loanwords)
- [x] Audio effects (echo, Schroeder reverb, fades, loudness normalisation for rendered speech)
- [x] Multi-speaker dialogue (scripted conversations in library voices, gap or crossfade joins)
- [x] Long-form narration (multi-chapter documents in library voices, chapter index + SRT captions)
- [x] Packaging + deployment (Docker image, PyPI-ready metadata, CHANGELOG)
- [x] API token authentication (Bearer token on `/v1/*` — `--token` / `--token-file` / `VOICE_STUDIO_TOKEN`, Web UI token box)
- [x] API rate limiting (120 requests/minute per key on `/v1/*` — `--rate-limit` / `VOICE_STUDIO_RATE_LIMIT`, 429 + `Retry-After`; auth still answers 401 first, `GET /` + `GET /health` exempt)
- [x] Streaming synthesis (sentence-sized chunks rendered one at a time — `iter_speech_chunks` / `speak_streamed`, `voice-studio speak --stream`)
- [x] Voice similarity matrix (every voice compared against every other — `voice-studio matrix`, `GET /v1/voices/matrix`; nearest neighbours + duplicate clusters)
- [x] Text normalisation expansion (amounts, dates, times, ordinals, years, grouped numbers, abbreviations spoken as words — `voice_studio.normalize`; bare numbers keep the per-digit reading)
- [x] Persistent configuration (remembered defaults in `~/.voice-studio/config.json` — `voice-studio config list/get/set/unset/path`; default voice/style/lexicon for `speak`, library/lexicon/history paths, `serve` host/port/token-file/rate-limit, `batch` workers)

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

For a hands-on tour without memorising flags, start the interactive
mode — one command per line (`help`, `list`, `analyze`, `speak`,
`clone`, `compare`, `quit`); spoken and cloned audio lands in
`repl-out/`:

```bash
voice-studio repl
voice-studio> speak Alice Hello from the red planet.
Spoke 5 words in 'Alice' (2.6s, similarity 0.936) -> repl-out/speak-alice-5w.wav
```

Or run the API server in a container (the voice library lives in
a volume, so cloned voices survive restarts):

```bash
docker compose up --build
curl http://127.0.0.1:8000/health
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

### Several clips, noisy recordings

One clip is rarely the whole story — give `analyze` several clips
of the same voice and it averages them into one steadier profile,
after denoising and levelling each clip. A single clip can also be
denoised with `--denoise` (off by default for one clip, on for
several; `--no-denoise` turns it off).

```bash
# Three phone recordings of the same voice -> one averaged profile.
voice-studio analyze take1.wav take2.wav take3.wav --name alice --save alice.json

# Denoise a single noisy clip before analysis.
voice-studio analyze noisy.wav --denoise --save noisy.json

# Run the demo (three noisy clips vs one clean profile):
python examples/multi_reference_demo.py
```

Conditioning is a gentle spectral gate: the noise spectrum is
estimated from the quietest frames and subtracted once, keeping at
least half of every bin — aggressive gating was measured to distort
the voice itself. Measured on synthetic voices with white noise
added (see the demo): a single noisy clip scores 0.86 against the
clean profile, denoised 0.90, three clips averaged 0.86, and three
clips averaged + denoised 0.92. Short clips (under 0.5 s of usable
speech) are rejected by name instead of dragging the average down.

### Reference quality — check the recording before cloning

A clone is only as good as its reference, so every analysis scores
the recording first (on the raw clip, before conditioning can hide
the flaws) and `analyze` prints the verdict with tips when it is
`usable` or `poor`. The check measures voiced duration and fraction,
level and clipping, an SNR estimate from the quietest frames, and
pitch stability — and `voice-studio quality` runs the same check
standalone.

```bash
# Score a recording before cloning from it.
voice-studio quality reference.wav
# Reference quality: usable
#   Duration: 3.0s (3.0s of speech, 100% voiced)
#   SNR: 4 dB
#   Level: RMS 0.1798, peak 1.000, clipped 0.0%
#   Pitch spread: ±1.0 semitones
#   Issue: very noisy (SNR 4 dB)
#   Tip: record in a quieter room, or analyse with --denoise
```

Measured baseline (`docs/quality-baseline.md`, from
`python examples/quality_demo.py`): a clean 3 s reference scores
`excellent`; heavy noise (RMS 0.12) drops it to `usable` at SNR
4 dB, 3.7% clipping to `good`, a 0.5 s clip and pure silence to
`poor`. For several clips, `analyze` reports one quality entry per
clip and surfaces the worst as the headline.

### Voice activity detection — find the speech in a recording

`voice-studio vad` scans a recording for its speech segments —
frame energies against the clip's own noise floor, a 250 ms
hangover that bridges the pauses inside an utterance, and a
minimum-duration filter that drops blips. The quality report above
uses the same detector for its segment count and longest pause.
`--extract` keeps just the speech, handy for trimming a rambling
recording before cloning from it.

```bash
# List the speech segments of a recording.
voice-studio vad reference.wav
# Speech segments: 1 (61% of 5.0s)
#   1. 0.99s - 4.02s (3.03s)

# Same report as JSON, and a speech-only WAV on the side.
voice-studio vad reference.wav --json --extract speech-only.wav
```

Measured baseline (`docs/vad-baseline.md`, from
`python examples/vad_demo.py`): a clean 3 s reference is one
segment at 100%; the same clip padded with 1 s of silence each
side is still one segment (0.99–4.02 s, 61% speech); two
utterances split by a 0.6 s gap come out as two segments; steady
noise (RMS 0.02) invents no speech in the silence; pure silence
has no segments at all.

## Streaming synthesis

`speak` renders the whole text before returning anything, so a
long passage pays the full render cost up front. Streaming splits
the text into sentence-sized chunks (whole sentences, capped at
240 characters — a longer sentence splits at word boundaries) and
renders them one at a time, so playback can start on the first
sentence while later ones are still synthesising. Each chunk is
rendered with its own deterministic seed (`seed + chunk index`),
so re-iterating with the same seed reproduces the same audio, and
each chunk carries its own pitch contour and measurements.

```bash
# Speak a long passage, reporting each chunk as it lands.
voice-studio speak bob.json "Hello world, this is Mars. ..." --out long.wav --stream
# chunk 1/2: 14.12s, 'hello world, this is voice cloning on mars. ...'
# chunk 2/2: 15.67s, 'the dust storm is coming, ...'
# Streamed in sentence-sized chunks (first chunk rendered first).
```

```python
from voice_studio.stream import iter_speech_chunks, speak_streamed

for chunk in iter_speech_chunks(long_text, model):
    play(chunk.samples)  # first chunk arrives before the rest renders

result = speak_streamed(long_text, model)  # same shape as speak()
```

Effects and SSML markup are not supported while streaming —
echo and reverb need the whole utterance to place their tails,
so use `speak` for effected speech or apply effects to the
assembled result afterwards. Measured baseline
(`docs/streaming-baseline.md`, from
`python examples/stream_demo.py`): on a 308-character passage in
two chunks, the first chunk (14.12 s of audio) is ready after
0.39 s of wall time versus 0.82 s for the whole render, and the
assembled streamed audio matches the whole render (29.79 s vs
29.85 s, similarity 0.942 vs 0.943).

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

Cloning reshapes a base recording toward the reference voice in three
steps: a formant-preserving pitch shift moves the pitch to the
model's mean F0 (clamped to a 0.5–2.0 ratio) — the harmonics move
while the resonances stay where the source put them, via a cepstral
envelope correction — then timbre matching reshapes the spectrum
toward the model's average spectral shape, reconstructed from its
MFCC means, and a spectral tilt moves the brightness toward the
model's spectral centroid. Use `--no-formant-preservation` on the
`clone` command for the plain phase-vocoder shift, which moves the
formants with the pitch, and `--no-timbre-match` to skip the timbre
reshaping. A `VoiceModel` is
the clonable form of a profile — target pitch, brightness and timbre
stats decoded from the embedding — and it round-trips through JSON
without the audio. There is also a synthesis-side path
(`clone_utterance`): adapt a synthetic speaker's pitch and formants
to the model, which is what text-to-speech will drive.

Measured on the synthetic speakers (clone A toward B, target 190 Hz):

| Path | Pitch | Similarity to B |
| --- | --- | --- |
| Base utterance (A) | 111 Hz | 0.679 |
| Waveform clone (`clone_voice`) | 190 Hz | 0.932 |
| Synthesis clone (`clone_utterance`) | 177 Hz | 0.950 |

Two things the build caught, worth knowing if you extend it: the
time-stretch frame count and the stretch factor were both inverted
in the first version (pitch moved by 1/ratio), and the 25 ms pitch
tracker cannot read F0 below ~100 Hz — the Hann window kills the
autocorrelation at a two-period lag — so clone measurements use
50 ms frames for pitch.

## Text-to-speech synthesis

```bash
# Speak text in the cloned voice (profile from `analyze --save`).
voice-studio speak bob.json "Hello world, can you hear me?" --out spoken.wav

# Run the full demo (statement + question in speaker B's voice):
python examples/speak_demo.py
```

Speaking is three steps: the text is normalised (lower-cased,
digits spelled out, unsupported characters dropped), planned into
timed segments — one per letter, vowels longest, fricatives as
shaped noise, pauses at commas and sentence ends — with a
sentence-level pitch contour (statements drift down, questions rise
to 1.25x), then rendered as harmonic stacks shaped by the cloned
voice's adapted formants, so the output carries the speaker's
timbre and pitch.

Structured written forms are expanded into words before the
digit pass: amounts (`$12.50` → `twelve dollars fifty cents`),
dates (`Dec 3, 2026` → `december third twenty twenty six`), times
(`3:45 pm` → `three forty five p m`), ordinals (`21st` →
`twenty first`), years (`2026` → `twenty twenty six`) and common
abbreviations (`Dr.` → `doctor`). Bare numbers keep the historic
per-digit reading (`911` → `nineoneone`), and ambiguous forms are
left alone rather than guessed at — numeric slash dates
(`12/02/2026`) and `st.` (street vs saint) pass through untouched.
See `docs/normalization-baseline.md` for the full table.

Measured on the synthetic speakers (speaker B, target 190 Hz):

| Text | Pitch | Similarity to B |
| --- | --- | --- |
| "Hello world, this is voice cloning on Mars." | 177 Hz | 0.924 |
| "Can you hear me now?" | 214 Hz | 0.905 |

The statement sits below target and the question above it on
purpose — that is the prosody contour, not an error. Output is
deterministic for a fixed seed. One more thing the tests caught:
tabs were stripped before whitespace was collapsed, gluing words
together — whitespace is normalised before unsupported characters
are dropped now.

### Speaking styles

The same voice can deliver a line six ways — a style changes *how*
it speaks (pitch, tempo, energy, pauses), never *whose* voice it is:

```bash
# List the styles, then speak one line happily:
voice-studio styles
voice-studio speak bob.json "Hello world!" --out happy.wav --style happy
```

| style | pitch | tempo | energy | pauses |
| --- | ---: | ---: | ---: | ---: |
| neutral | ±0 st | 1.00x | 1.00x | 1.0x |
| happy | +2 st | 1.15x | 1.10x | 0.8x |
| excited | +3 st | 1.30x | 1.15x | 0.7x |
| sad | −2 st | 0.80x | 0.70x | 1.6x |
| angry | +1 st | 1.25x | 1.15x | 0.6x |
| calm | −1 st | 0.90x | 0.80x | 1.3x |

Styles also work in the API (`POST /v1/speak` takes a `"style"`
field) and in batch jobs (a speak task takes `"style"`). Measured
on speaker B — one sentence, all six styles — duration spans
4.79–8.80 s and pitch 169–226 Hz, while similarity to B never drops
below 0.90 (full table in `docs/style-baseline.md`, demo in
`examples/style_demo.py`).

### Prosody transfer

A style is a preset; a prosody transfer is a recording. Give
`speak` a source utterance and the text is delivered with that
recording's melody — its pitch rises and falls and its loud and soft
parts — while the voice stays the cloned one:

```bash
# Speak a line in Bob's voice with Alice's question-like rise:
voice-studio prosody alice-question.wav bob.json \
  --text "Hello world, can you hear me?" --out spoken.wav
```

The contour is stored relative to the source's median pitch, so it
transfers onto any voice without dragging the target's pitch up or
down to the source's. The API takes the same source as a
`"prosody"` base64 WAV on `POST /v1/speak`. Measured on speaker B
with a source rising 150 → 300 Hz: the output's first half sits at
151 Hz and its second half at 237 Hz (neutral: 180 → 202 Hz), mean
pitch barely moves (190 → 191 Hz), and similarity to B stays 0.900
(full table in `docs/prosody-baseline.md`, demo in
`examples/prosody_demo.py`). Only pitch and energy transfer — rhythm
is still the planner's own, so a fast source does not make the output
fast, and sources under 0.5 s or with too little voiced speech are
refused rather than transferred badly.

### SSML-lite markup

Styles and prosody transfer steer delivery from outside the text;
SSML steers it from inside. Pass `--ssml` to `voice-studio speak`
(or `"ssml": true` on `POST /v1/speak`, or `"ssml": true` on a batch
speak task) and the text is parsed as a small, safe subset of SSML:

```bash
voice-studio speak bob.json --ssml --out spoken.wav \
  "Wait for it. <break time=\"1s\"/> <emphasis level=\"strong\">Now</emphasis> go. \
   The code is <say-as interpret-as=\"digits\">123</say-as>."
```

- `<break time="500ms"/>` or `<break strength="strong"/>` — a pause
  (weak 0.25 s, medium 0.5 s, strong 1.0 s, x-strong 1.5 s; a bare
  `<break/>` is medium).
- `<emphasis level="strong|moderate|reduced">…</emphasis>` — louder
  (and slightly higher) for strong, quieter for reduced.
- `<prosody rate="slow|fast" pitch="+2st">…</prosody>` — tempo and
  pitch for the enclosed text (`rate` also takes `x-slow`/`x-fast`
  or a percentage like `120%`; `pitch` takes semitones or
  `high`/`low`/`medium`).
- `<say-as interpret-as="digits|characters">…</say-as>` — spell digits
  one by one (`123` → "one two three") or spell characters.
- `<s>…</s>` / `<p>…</p>` — a sentence / paragraph pause follows.

Unknown, mismatched or unclosed tags and bad attribute values raise
an error instead of being silently dropped, so a markup typo cannot
quietly change the read — and SSML and a prosody source cannot be
combined in one request (both steer delivery). Measured on speaker B
(full table in `docs/ssml-baseline.md`, demo in
`examples/ssml_demo.py`): a 1 s break adds 0.94 s, fast vs slow
prosody reads 1.74 s vs 2.72 s at the same pitch, `+4st` reads at
224 Hz as designed, emphasis lifts the word's within-clip contrast
from 1.42x to 1.86x, and similarity never drops below 0.86. Honest
limit: the sentence contour restarts at each run boundary, so a
break or a markup change resets the melody mid-sentence.

### Pronunciation lexicon

Names, acronyms and loanwords often come out wrong from a
letter-by-letter planner, so a lexicon maps a word or phrase to the
spelling it should be spoken as — `SQL -> sequel`, `Muse -> myooz`,
`GIF -> jif`, `New York -> new yawk`. Substitution is
case-insensitive, word-boundary matched (`SQL` never fires inside
`MySQL`) and longest-phrase-first, and it runs before normalisation,
so it composes with styles, SSML and prosody:

```bash
# Manage the lexicon (default: ~/.voice-studio/lexicon.json).
voice-studio lexicon add SQL sequel
voice-studio lexicon add "New York" "new yawk"
voice-studio lexicon list
voice-studio lexicon remove SQL

# Speak with a one-off lexicon file (or the managed one via --lexicon).
voice-studio speak alice.json "I know SQL." --out sql.wav --lexicon lexicon.json
```

A lexicon is a plain JSON file (`{"version": 1, "entries": {...}}`),
so it can be edited by hand and shared; keys must be words of
letters, replacements speakable text. The API takes the same entries
inline (`POST /v1/speak`, `"lexicon": {"SQL": "sequel"}`) and batch
speak tasks take a `"lexicon"` object. Measured on speaker B (full
table in `docs/lexicon-baseline.md`, demo in
`examples/lexicon_demo.py`): the four-entry lexicon rewrites the
spoken text, the audio runs 5.66 s vs 5.19 s plain, and similarity
stays at 0.931 vs 0.921 — the voice is unchanged, only the words are.

### Audio effects

Spoken output is dry by design; a small post-processing chain makes
a line sound finished — an echo for a cavernous announcement, a
touch of reverb for warmth, fades so a clip does not start or end
with a click, and loudness normalisation so clips from different
voices sit at the same level:

```bash
voice-studio speak alice.json "Hello, Mars." --out mars.wav \
  --effect fade --effect "reverb:mix=0.4,room=0.7" --effect echo
```

Effects apply in the order given (each `--effect` is a name, or
`name:k=v,...` with parameters) and the chain is peak-capped at
0.99, so no effect can clip. The API takes the same chain on
`POST /v1/speak` (`"effects": ["echo", {"name": "reverb", "params":
{"mix": 0.4}}]`) and batch speak tasks take an `"effects"` list;
prosody + effects is refused with 400, because the prosody path
renders separately and would silently drop them. Measured on
speaker B (full table in `docs/effects-baseline.md`, demo in
`examples/effects_demo.py`): echo adds a 0.75 s tail (4.29 s ->
5.04 s), reverb and loudness leave the length alone, loudness
targets RMS so the peak drops to 0.83, and similarity stays
0.92–0.96 across every chain.

### Multi-speaker dialogue

A conversation is a script — one turn per line, tagged with the
voice that speaks it — rendered turn by turn in the library's
voices and joined into a single WAV:

```
[alice] Hello, Bob. Did you see the launch?
[bob:excited] I did! The whole dome was shaking.
[alice] Then we should watch the replay tonight.
```

```bash
voice-studio dialogue chat.txt --out chat.wav
voice-studio dialogue chat.txt --out chat.wav --crossfade-ms 150
voice-studio dialogue chat.txt --out chat.wav --json
```

Lines starting with `#` are comments, blank lines are ignored, and
a line without a tag continues the previous turn. The optional
`:style` after a voice name speaks that turn in a style
(neutral/happy/excited/sad/angry/calm). Turns join with 0.4 s of
silence by default (`--gap`); `--crossfade-ms` overlaps the turns
with a linear crossfade instead, so a fast back-and-forth sounds
continuous. The report lists every turn with its start time, pitch
and similarity, so a drifted voice shows up at a glance. The API
takes the same script on `POST /v1/dialogue`, and batch jobs take a
`dialogue` task (`"script"` inline or `"script_file"`). Measured on
the demo script (full table in `docs/dialogue-baseline.md`, demo in
`examples/dialogue_demo.py`): 3 turns, 21 words, 11.2 s gapped
(10.1 s crossfaded), Alice 106–119 Hz against her 112 Hz target,
Bob 200 Hz excited against his 190 Hz target, mean similarity
0.921.

### Long-form narration

A whole document — chapters in different voices, like an audiobook
— is a plain-text file with `# ` for the document title, `## ` for
chapter headings, and `@voice` / `@style` directives that pick the
voice and delivery for the chapter they sit in (or, placed before a
heading, for the following chapter):

```
# Mars Log
@voice alice
@style calm

## Chapter One: Arrival
The dome lights came on at dawn. Nobody had slept.

## Chapter Two: The Storm
@voice bob
@style excited
Dust rolled over the ridge like a red tide.
```

```bash
voice-studio narrate log.txt --out log.wav --index log.json --srt log.srt
voice-studio narrate log.txt --out log.wav --voice alice --chapter-gap 1.5 --json
```

Lines starting with `#` (other than the title) are comments, blank
lines are ignored, and consecutive non-blank lines inside a chapter
join into one paragraph. Paragraphs join with 0.6 s of silence by
default (`--paragraph-gap`), chapters with 1.0 s (`--chapter-gap`).
The chapter index JSON lists every chapter with its start time,
duration, word count, pitch and similarity, and the SRT file has one
caption entry per sentence — the word timings come from the same
segment plan the audio is rendered from, so the captions track the
speech. Measured on the demo document (full table in
`docs/narration-baseline.md`, demo in
`examples/narration_demo.py`): 2 chapters, 57 words, 27.8 s, Alice
calm 102 Hz against her 112 Hz target, Bob excited 192 Hz against
his 190 Hz target, mean similarity 0.931.

The same render is available as `POST /v1/narrate` (document plus
optional `seed`, `chapter_gap_s` / `paragraph_gap_s`,
`default_voice` and an `srt` flag — returns the WAV, the chapter
report and the SRT captions), as a batch `narrate` task (`document`
inline or `document_file`, WAV to `out`, captions to `srt_out`), and
in the Web UI's section 7, which posts the document and offers the
WAV and SRT downloads. Measured on the API demo document: 2
chapters, 16 words, 7.8 s, mean similarity 0.942, 2 SRT entries —
identical through the API and the batch runner, because both call
the same renderer.

## Voice library

```bash
# Save a profile into the library (default: ~/.voice-studio/library).
voice-studio library add alice.json --tags narrator,warm --notes "Demo voice"

# List, show, search, or remove voices.
voice-studio library list
voice-studio --list-voices
voice-studio library show Alice
voice-studio library search narrator
voice-studio library remove Bob

# Find the voices closest to a new profile.
voice-studio library similar alice-2.json --top 3

# Share one voice, or the whole library, as portable JSON.
voice-studio library export Alice --out alice-voice.json
voice-studio library import alice-voice.json
voice-studio library export-pack --out voices-pack.json
voice-studio library import-pack voices-pack.json
```

#### Voice bundles

For sharing a single voice, a `.voice` bundle is the portable unit:
one ZIP holding the voice's profile, its tags and notes, and (optionally)
its reference WAVs — with a SHA-256 checksum over the profile, so a
bundle edited after export is refused on import instead of silently
loading a different voice.

```bash
# Export Alice, including her reference recording.
voice-studio bundle export Alice --out alice.voice --reference samples/speaker-a-1.wav

# Import it into another machine's library.
voice-studio bundle import alice.voice
voice-studio bundle import alice.voice --overwrite
```

A bundle round-trips losslessly: the profile is stored verbatim, so the
imported voice has an embedding similarity of 1.000 with the original
and speaks identically (see `docs/bundle-baseline.md`). Run the demo:

```bash
python examples/bundle_demo.py
```

A library is a directory with one JSON file per voice: the speaker
profile (embedding + measurements, no raw audio) plus tags, a note,
and the date it was added. Point at a different library with
`--library <dir>` or the `VOICE_STUDIO_LIBRARY` environment variable.
Names are unique case-insensitively, and importing a pack aborts
before writing anything if a name already exists (unless
`--overwrite` is given). Run the demo:

```bash
python examples/library_demo.py
```

### Managing voices

```bash
# Rename a voice, add or remove tags.
voice-studio library rename Alice Alicia
voice-studio library tag Alicia lead warm
voice-studio library untag Alicia warm

# Summary numbers, and pairs that sound like the same speaker twice.
voice-studio library stats
voice-studio library duplicates --threshold 0.95

# Clone and speak can take a library voice by name — no profile file.
voice-studio clone --voice Alicia base.wav --out cloned.wav
voice-studio speak --voice Alicia "Hello world" --out spoken.wav
```

### Batch operations and backups

```bash
# Import every voice JSON in a directory (bad files are skipped).
voice-studio library import-dir ./incoming-profiles

# Drop near-duplicates, keeping the first (or newest) of each pair.
voice-studio library prune --threshold 0.95 --keep newest

# A Markdown report of the whole library, on screen or to a file.
voice-studio library report
voice-studio library report --out library-report.md

# A timestamped pack backup (voice-library-YYYYMMDD-HHMMSS.json).
voice-studio library backup --dir ./backups
```

Run the batch demo:

```bash
python examples/library_batch_demo.py
```

### Batch jobs

One job file runs a whole list of studio tasks in order — speak,
clone, analyze, evaluate, verify, dialogue, narrate, identify,
matrix, quality — and records each outcome. A failed task
is reported and the batch carries on (unless `--stop-on-error` is
given), so one bad clip does not lose the rest of the run.

```bash
voice-studio batch jobs.json --report report.md --result-json result.json
```

A job file (see `examples/batch-jobs.json`):

```json
{
  "version": 1,
  "out_dir": "batch-out",
  "defaults": {"voice": "Alice"},
  "jobs": [
    {"type": "analyze", "wav": "samples/speaker-a-1.wav", "name": "Alice", "out": "alice.json"},
    {"type": "speak", "text": "Welcome to Mars.", "out": "welcome.wav"},
    {"type": "clone", "wav": "samples/speaker-a-2.wav", "out": "cloned.wav"},
    {"type": "evaluate", "wav": "samples/speaker-a-1.wav", "out": "eval.md"},
    {"type": "verify", "wav": "samples/speaker-a-2.wav", "out": "verify.md"},
    {"type": "dialogue", "script": "[Alice] Hello, Bob.\n[Bob] Hi, Alice.", "out": "chat.wav"},
    {"type": "narrate", "document": "# Mars Log\n\n## Chapter One: Arrival\nThe dome lights came on.", "out": "log.wav", "srt_out": "log.srt"},
    {"type": "identify", "wav": "samples/speaker-a-1.wav", "out": "identify.md"},
    {"type": "matrix", "out": "matrix.md", "json_out": "matrix.json"},
    {"type": "quality", "wav": "samples/speaker-a-1.wav", "out": "quality.md"}
  ]
}
```

Three of the task types are checks that can fail the batch on purpose:
`identify` fails when no library voice clears the threshold (default
0.85), so an unknown speaker stops the run; `quality` fails when the
reference verdict is `poor`, so a bad recording never gets cloned;
`matrix` always passes and writes the full similarity table plus
duplicate clusters, so a nightly batch can audit the library.

Voices come from the library by name (`"voice"`) or a profile file
(`"profile"`); a file-level `"defaults"` object supplies a voice for
tasks that do not name one. Input paths are relative to the job
file; output paths are relative to `out_dir` (or the job file's
directory when it is not set). The Markdown report lists every task
with its status and measurements; `--result-json` writes the same
results as machine-readable JSON. Run the batch demo:

```bash
python examples/batch_demo.py
```

#### Parallel batches

Tasks are independent (each writes its own output file), so a long job
file can run them concurrently. Set `"workers"` in the job file
(1–16, default 1), or pass `--workers N` on the command line, which
overrides the job file:

```bash
voice-studio batch jobs.json --workers 4
```

Results are reported in task order and are identical to a sequential
run — only the wall time changes. With `--stop-on-error`, a failed
task stops new tasks from starting (they are recorded as `skipped`);
tasks already running finish normally. Measured on a 6-task speak job:
1.93 s sequential vs 1.48 s on 4 workers (1.31x); the gain is modest
because TTS rendering is largely GIL-bound, and grows with longer or
I/O-heavy batches (see `docs/parallel-batch-baseline.md`). Run the demo:

```bash
python examples/parallel_batch_demo.py
```

## Quality evaluation

Every clone and spoken utterance is scored against its voice model
on four measurable axes:

- **similarity** — cosine similarity between the output's speaker
  embedding and the model's (same-speaker recordings score 0.96+,
  different speakers 0.60–0.74);
- **pitch accuracy** — measured mean F0 against the target, in
  semitones (12 semitones is an octave);
- **brightness accuracy** — spectral centroid against the target,
  as a relative error, measured on non-silent frames only so TTS
  pauses do not count as 0 Hz;
- **artifacts** — clipping, DC offset, level, crest factor and
  silence fraction.

The axes combine into one overall score (similarity 0.50, pitch
0.25, brightness 0.15, artifacts 0.10) with a verdict band
(excellent ≥ 0.85, good ≥ 0.70, fair ≥ 0.50, otherwise poor). A
case passes at similarity ≥ 0.80, pitch error ≤ 2 semitones (the
bar adapts to the speaker's own pitch spread, so a raw recording
of the same voice is not failed for natural variation) and
clipping ≤ 1%.

```bash
# Score one recording against a profile (exit 1 when it fails).
voice-studio evaluate alice.json recording.wav
voice-studio evaluate alice.json recording.wav --report eval.md

# Run the gold set: waveform clones both ways between the two
# synthetic speakers, plus TTS in each voice (exit 1 on any fail).
voice-studio eval
voice-studio eval --report docs/eval-baseline.md
```

Baseline (2026-11-29, `docs/eval-baseline.md`):

| case | kind | similarity | pitch error | brightness error | overall | verdict |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| clone-a-as-b | clone | 0.945 | +0.03 st | -13.3% | 0.951 | excellent |
| clone-b-as-a | clone | 0.860 | +0.53 st | -0.3% | 0.908 | excellent |
| speak-b-statement | speak | 0.922 | -1.32 st | -29.6% | 0.861 | excellent |
| speak-a-question | speak | 0.902 | +1.84 st | -49.6% | 0.800 | good |

4/4 cases passed, mean similarity 0.907, mean pitch error 0.93
semitones, mean overall 0.880. Two readings of the table are
honest, not defects to hide: the B→A clone is still the hardest
case (0.860 similarity — the formant-preserving shift plus timbre
matching lifted it from 0.679, where the plain vocoder dragged
the formants down with the pitch), and brightness errors run
negative on the TTS cases (the model's centroid target includes
pause noise from reference analysis, while the gated measurement
excludes pauses; TTS vowels also use classic formants). The axis
still catches relative regressions — a darker clone scores worse
than a brighter one.

Run the eval demo:

```bash
python examples/eval_demo.py
```

### Evaluation history

The gate answers "is the quality good right now?" — the history
answers "is it getting better or worse?" Every `eval --record`
appends one JSON line (timestamp, label, headline metrics,
per-case scores) to `~/.voice-studio/eval-history.jsonl`, and
`eval-history` prints the trend plus any regressions against the
previous run: a mean similarity or overall drop past 0.02, a mean
pitch error up by half a semitone, a case losing 0.05 similarity,
or a case flipping pass → fail.

```bash
voice-studio eval --record --label v0.1.0
voice-studio eval-history
```

Two runs of the same pipeline at seeds 0 and 1
(`docs/eval-history-baseline.md`): seed 0 passes 4/4 at 0.880
overall, seed 1 passes 3/4 at 0.842 — the flagged regression is
the known seed-sensitive clone-b-as-a case (0.860 at seed 0,
0.561 at seed 1), not a code change. The history is a plain text
log: read it, grep it, delete it — no database, no lock-in.

## Speaker verification

Cloning a voice is only half the story — a studio that hands out
cloned voices also needs to check them. Verification asks whether
a test clip matches the speaker profile it claims to be, on the
same cosine similarity the analysis stage measures, and answers
accept or reject against a threshold.

```bash
# Accept when the clip matches alice's voice (exit 0), reject otherwise (exit 1).
voice-studio verify alice.json recording.wav
voice-studio verify alice.json recording.wav --threshold 0.9

# Same check against a voice in the library.
voice-studio verify --voice alice recording.wav

# Measure the threshold instead of verifying a clip: the EER point
# where false accepts and false rejects cross on the synthetic speakers.
voice-studio verify --calibrate
voice-studio verify --calibrate --report docs/verification-baseline.md
```

Baseline (2026-11-29, `docs/verification-baseline.md`): 10 genuine
pairs (same speaker, different recordings) score 0.990–0.999, 10
impostor pairs (the other speaker) score 0.620–0.704, so the two
bands do not overlap at all — the equal error rate is 0.0% at a
threshold of 0.847, and the 0.85 default sits in the empty band
between them. That is a synthetic-speaker measurement, not a claim
about real voices: two speakers that sound alike in real life
would narrow the gap, and the threshold should be re-calibrated
on real recordings before it guards anything that matters.

Run the verification demo:

```bash
python examples/verify_demo.py
```

Verification is also available over the HTTP API
(`POST /v1/verify`, same fields as `/v1/evaluate` plus an optional
`threshold`) and as a batch task
(`{"type": "verify", "wav": "clip.wav"}` — a rejected clip fails
the task, like a failed evaluation).

### Speaker identification

Verification asks "is this Alice?"; identification asks "who is
this?" — the same embedding scored against every voice in the
library, ranked closest first, and the closest voice is named
only when it clears the threshold.

```bash
# Who is speaking in this clip?
voice-studio identify recording.wav
voice-studio identify recording.wav --top 1 --threshold 0.9
```

On the synthetic speakers an A clip ranks alice 0.996 over bob
0.617 and is identified as alice; a B clip ranks bob 0.995. When
no voice clears the threshold the clip is reported as an unknown
speaker (exit 1) instead of guessing.

### Voice similarity matrix

Identification compares one clip against the library; the matrix
compares the library against itself — every voice scored against
every other voice, so near-duplicates (the same speaker added twice
under different names) and near-twins show up at a glance. Each
voice also gets its nearest neighbours, and voices linked by a
similarity at or above the threshold are grouped into duplicate
clusters (union-find, so a chain A~B, B~C lands in one cluster even
when A and C sit just below the threshold of each other).

```bash
# Markdown table + nearest neighbours + clusters.
voice-studio matrix
voice-studio matrix --json
voice-studio matrix --threshold 0.99 --out matrix.md

# Same report over HTTP (?threshold sets the cluster threshold).
curl "http://localhost:8000/v1/voices/matrix?threshold=0.95"
```

Baseline (2026-12-02, `docs/matrix-baseline.md`): a three-voice
library with two recordings of speaker A (alice, alice-twin) and
one of speaker B scores alice ~ alice-twin at 0.980, both ~0.68–0.72
to bob — one duplicate cluster (alice, alice-twin), mean similarity
0.792.

Run the matrix demo:

```bash
python examples/matrix_demo.py
```

## Voice morphing

A cloned voice is a point in embedding space, so the space
between two voices is a voice too. Morphing blends two speaker
profiles — timbre by spherical interpolation of their embeddings,
pitch by geometric mean — into a new voice that can be cloned,
spoken, or saved to the library.

```bash
# Blend alice and bob halfway and save the new voice.
voice-studio morph alice.json bob.json --weight 0.5 --save blend.json

# Blend mostly alice, and speak a sentence in the blended voice.
voice-studio morph alice.json bob.json --weight 0.25 \
  --speak "Hello from a blended voice." --out blend.wav
```

Baseline (2026-11-29, `docs/morph-baseline.md`): blending the two
synthetic speakers is symmetric — at weight 0.5 the blend scores
0.907 to each parent, and the pitch (153 Hz) is the geometric mean
of the parents' 117 Hz and 201 Hz. Speaking in the halfway voice
scores 0.899 similarity to the blend.

Run the morph demo:

```bash
python examples/morph_demo.py
```

## HTTP API

The whole studio is also a JSON HTTP API (stdlib `http.server`,
no extra dependencies), so another process or a web page can drive
it. Audio travels as base64-encoded WAV; profiles are the same JSON
`analyze --save` writes.

```bash
# Serve on 127.0.0.1:8000 (binds localhost only by default).
voice-studio serve
voice-studio serve --host 0.0.0.0 --port 8123 --library ~/my-voices
```

| Method | Path | Body / returns |
| --- | --- | --- |
| GET | `/` | the browser Web UI (HTML page, no JSON) |
| GET | `/health` | `{"status": "ok", "version": ...}` |
| GET | `/v1/voices` | library list (name, tags, mean F0, …) |
| GET | `/v1/voices/<name>` | one voice's full profile |
| GET | `/v1/voices/matrix` | pairwise similarity matrix + nearest neighbours + duplicate clusters; optional `?threshold=0.95` |
| POST | `/v1/voices` | `{"profile": {...}, "tags": [...], "notes": "..."}` → 201, 409 on duplicate |
| DELETE | `/v1/voices/<name>` | removes the voice |
| POST | `/v1/analyze` | `{"wav_base64": "...", "name": "alice"}` → speaker profile + quality report |
| POST | `/v1/compare` | `{"wav_a_base64": "...", "wav_b_base64": "..."}` → similarity + verdict |
| POST | `/v1/clone` | `{"voice": "alice"` or `"profile": {...}`, `"wav_base64": "..."}` → cloned WAV + measurements |
| POST | `/v1/speak` | `{"voice": "alice", "text": "Hello from Mars."}` → spoken WAV + measurements; optional `"style"`, `"ssml"`, `"lexicon"` (word -> spelling), `"effects"` (echo/reverb/fade/loudness) and `"prosody"` (base64 WAV) |
| POST | `/v1/speak/stream` | `{"voice": "alice", "text": "Long passage..."}` → NDJSON over chunked transfer encoding: one `{"event": "chunk", "index", "text", "wav_base64", ...}` per sentence-sized chunk, then `{"event": "done", "chunks", "duration_s"}`; same `"style"`/`"seed"`/`"lexicon"` options as `/v1/speak`, but no `"ssml"` or `"effects"` (streaming renders plain text only) |
| POST | `/v1/dialogue` | `{"script": "[alice] Hello.\n[bob] Hi.", "gap_s": 0.4}` → joined dialogue WAV + per-turn report; optional `"crossfade_ms"` and `"seed"` |
| POST | `/v1/narrate` | `{"document": "# Mars Log\n\n## Chapter One: Arrival\nThe dome lights came on.", "srt": true}` → joined narration WAV + per-chapter report + SRT captions; optional `"seed"`, `"chapter_gap_s"`, `"paragraph_gap_s"`, `"default_voice"` |
| POST | `/v1/evaluate` | `{"voice": "alice", "wav_base64": "..."}` → the four evaluation axes |
| POST | `/v1/verify` | `{"voice": "alice", "wav_base64": "...", "threshold": 0.85}` → similarity, threshold, accepted |
| POST | `/v1/identify` | `{"wav_base64": "...", "threshold": 0.85, "top_n": 3}` → the clip ranked against every library voice (`"best"`, `"ranked"`, `"identified"`); no `"voice"` needed — that is the point |

Errors are JSON too (`{"error": "..."}`) with 400 for bad input,
404 for an unknown voice or route, and 409 for a duplicate voice.
Bodies over 64 MB are rejected with 413. The routing is a pure
function (`VoiceStudioApi.handle`) with no socket involved, so the
full API is unit-tested without binding a port; the live server is
exercised by the curl tour in `examples/api.sh`.

### API token authentication

By default the API is open (it binds localhost only). To lock it
down — e.g. when binding `0.0.0.0` — start the server with a token:

```bash
voice-studio serve --token "a-long-random-secret"
# or keep the secret out of shell history entirely:
VOICE_STUDIO_TOKEN="a-long-random-secret" voice-studio serve
voice-studio serve --token-file ~/.voice-studio-token
```

With a token set, every `/v1/*` route requires
`Authorization: Bearer <token>` and answers 401
`{"error": "unauthorized"}` without (or with the wrong) one; the
check runs before routing, so an unauthenticated caller cannot
probe which routes exist. `GET /` (the Web UI page) and
`GET /health` stay public — the page has its own token box at the
top (saved in that tab only, via session storage) so the browser
keeps working against a locked server.

```bash
# In-process tour of the three auth states (no server needed):
python examples/auth_demo.py
```

### API rate limiting

Synthesis is CPU-bound, so one client hammering `/v1/speak` can
starve everyone else. Every `/v1/*` route is capped at **120
requests per minute per key** by default — per Bearer token when
the API runs with one, per client address otherwise. Over the
budget the API answers 429
`{"error": "rate_limited", "retry_after": <seconds>}` with a
`Retry-After` header, so a client can back off instead of
guessing. The auth check still runs first, so a bad token gets
its 401 even when the budget is spent, and `GET /` (the Web UI)
plus `GET /health` are exempt and never spend budget.

```bash
voice-studio serve --rate-limit 30   # 30/min per key
voice-studio serve --rate-limit 0    # disable limiting
VOICE_STUDIO_RATE_LIMIT=30 voice-studio serve
```

```bash
# In-process tour (no server needed):
python examples/ratelimit_demo.py
```

The window is fixed at 60 seconds and `retry_after` is rounded
up, so waiting that long guarantees a fresh window. See
`docs/ratelimit-baseline.md` for the measured behaviour.

```bash
# In-process tour of every endpoint (no server needed):
python examples/api_demo.py

# Live curl tour (run against `voice-studio serve`):
bash examples/api.sh
```

## Web UI

The API also serves a browser page at `GET /` — open
`http://127.0.0.1:8000/` after `voice-studio serve` and the whole
studio is clickable: analyse a reference WAV (with its quality
verdict), save the voice to the library, pick a voice, speak text in
it with any of the six styles (or tick "Parse text as SSML" to steer
the delivery with break/emphasis/prosody/say-as markup), add a
pronunciation lexicon (`SQL=sequel, Muse=myooz`) and tick audio
effects (echo, reverb, fade, loudness), clone a
recording, or verify a clip — with audio playback and WAV download
in the page. A dialogue section renders a `[voice]`-tagged script
between library voices (gap or crossfade between turns) and plays
the joined conversation back with a per-turn report. A narration
section renders a whole document (title, chapters, `@voice` /
`@style` directives) and plays the joined audiobook back with the
chapter report and a downloadable SRT file.

The page is a single self-contained HTML file
(`src/voice_studio/webui.py`): plain HTML/CSS/JS, no build step, no
CDN, no external dependencies, so it works offline. It calls the same
JSON endpoints as the CLI and curl tours — the browser is just another
API client, not a second implementation.

```bash
# Live round trip through the real server (page + health + analyze/save/speak):
python examples/webui_demo.py
```

## Configuration

The studio remembers its defaults in `~/.voice-studio/config.json`
(a plain JSON file you can read and edit by hand, or point elsewhere
with `VOICE_STUDIO_CONFIG`). Only the keys you actually set are
stored; everything else falls back to the built-in defaults.

```bash
# Remember a default voice and style, then speak with no flags at all.
voice-studio config set default_voice alice
voice-studio config set default_style happy
voice-studio speak "Hello world" --out hello.wav

# Show everything remembered, one value, or the file's path.
voice-studio config list
voice-studio config get port
voice-studio config path

# Forget one default (or `config set <key> none`).
voice-studio config unset default_style
```

| Key | What it remembers |
| --- | --- |
| `default_voice` | Voice `speak` / `clone` use when no profile file or `--voice` is given |
| `default_style` | Style `speak` uses when `--style` is omitted |
| `library_dir` | Where the voice library lives |
| `lexicon_path` | Lexicon `speak` applies when `--lexicon` is omitted |
| `eval_history_path` | Where `eval --record` appends gold-set runs |
| `host` / `port` | What `serve` binds to (defaults `127.0.0.1` / `8000`) |
| `rate_limit` | Requests/minute per key for `serve` (empty = server default 120) |
| `token_file` | File holding the API token `serve` requires |
| `workers` | Threads `batch` runs tasks on when `--workers` is omitted (empty = the job file's `workers`, else 1) |

Precedence is always: explicit flag > environment variable >
config file > built-in default. The token itself is never stored in
the config file — only the `token_file` path; keep the secret in the
file, out of shell history. A malformed config file fails loudly
(`error: ...`, exit 2) instead of being silently ignored.

## Documentation

- `docs/architecture.md` — module map, data flows and design
  decisions, for anyone reviewing or extending the code.
- `CHANGELOG.md` — what changed, with the measured numbers behind
  each feature.
- `docs/*-baseline.md` — one measured baseline per feature
  (styles, prosody, SSML, lexicon, effects, dialogue, narration,
  verification, quality, evaluation, morphing, config).
- Packaging: `pip install -e .` from a checkout, or `pip install`
  from the wheel / source distribution. The sdist ships the
  changelog, the `docs/` guides and baselines and the runnable
  `examples/` demos (see `MANIFEST.in`); generated sample audio is
  never shipped — regenerate it with
  `python examples/make_samples.py`. Check the install with
  `voice-studio --version`.

## Honest limitations

- This is a studio prototype, not a production TTS engine: the
  synthesis pipeline is built from first principles (signal
  processing + a small learned model), so quality will not match
  commercial voice-cloning services.
- Voice cloning can be misused for impersonation. The studio is
  for the user's own voice and consented recordings only.
- Downward pitch shifts clone worse than upward ones: a B→A clone
  (0.5x) reaches 0.86 similarity where A→B (1.7x) reaches 0.95.
  Formant preservation plus timbre matching (both on by default)
  closed most of the gap from 0.68, but the timbre reconstruction
  is coarse — 12 cepstral coefficients, no energy or broad-tilt
  term — so a downward clone still trails the upward one.

## License

MIT
