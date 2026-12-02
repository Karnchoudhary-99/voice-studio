"""Text-to-speech synthesis: speak arbitrary text in a cloned voice.

The pipeline is deliberately first-principles (stdlib + numpy, like
the rest of the studio):

1. :func:`normalize_text` lower-cases, spells out digits and drops
   anything unspeakable, so the planner only ever sees letters,
   spaces and sentence punctuation.
2. :func:`plan_segments` turns the normalised text into a timed
   segment plan — one segment per letter plus pauses — with a
   sentence-level pitch contour (declarative fall, question rise).
3. :func:`speak` renders the plan with the cloned voice's adapted
   speaker spec: each segment is a harmonic stack shaped by its
   formants, so vowels carry the speaker's timbre and the measured
   pitch tracks the model's mean F0.

Quality will not match a neural TTS engine — the honest limits in
the README apply — but the output is deterministic, offline, and
measurably in the cloned voice (see the similarity numbers in the
demo and the tests).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from voice_studio.audio import TARGET_SAMPLE_RATE, peak_normalize
from voice_studio.clone import VoiceModel, adapt_speaker_spec, measure_voice
from voice_studio.effects import EffectSpec, apply_effects, parse_effects
from voice_studio.embedding import cosine_similarity, embed_samples
from voice_studio.lexicon import Lexicon, apply_lexicon
from voice_studio.normalize import expand_spoken_forms
from voice_studio.style import StylePreset, parse_style
from voice_studio.synth import N_HARMONICS, SPEAKER_A, SpeakerSpec, formant_weight

# --- Text normalisation ------------------------------------------------

_DIGIT_WORDS = {
    "0": "zero",
    "1": "one",
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "nine",
}

# Classic vowel formants (F1, F2) in Hz — the third formant comes from
# the cloned speaker, so each vowel keeps the speaker's brightness.
VOWEL_FORMANTS = {
    "a": (730.0, 1090.0),
    "e": (530.0, 1840.0),
    "i": (270.0, 2290.0),
    "o": (570.0, 840.0),
    "u": (300.0, 870.0),
}

# Unvoiced fricatives are rendered as shaped noise, not harmonics.
FRICATIVES = frozenset("sfh")

# Segment durations in seconds.
VOWEL_DURATION = 0.14
VOICED_CONSONANT_DURATION = 0.07
FRICATIVE_DURATION = 0.09
WORD_GAP = 0.06
COMMA_PAUSE = 0.20
SENTENCE_PAUSE = 0.35

MAX_TEXT_CHARS = 2000


def normalize_text(text: str, lexicon: Lexicon | None = None) -> str:
    """Normalise raw text into the speakable alphabet.

    Lower-cases, spells out digits, keeps ``a-z``, spaces and the
    punctuation ``.,?!`` (plus the apostrophe, which is dropped), and
    collapses repeated whitespace. Raises ``ValueError`` when nothing
    speakable remains.

    Before the per-digit pass, structured written forms are expanded
    into words by :func:`voice_studio.normalize.expand_spoken_forms` —
    amounts ("$12.50" -> "twelve dollars fifty cents"), dates
    ("Dec 3, 2026"), times ("3:45 pm"), ordinals ("21st"), years
    ("2026") and common abbreviations ("Dr." -> "doctor"). Bare
    numbers keep the historic per-digit reading ("42" -> "four two"),
    so codes and phone numbers still sound right.

    ``lexicon`` (a :class:`~voice_studio.lexicon.Lexicon`) is applied
    first, so its spoken spellings are what gets normalised — "SQL"
    becomes "sequel" before the planner ever sees it.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if len(text) > MAX_TEXT_CHARS:
        raise ValueError(f"text is too long ({len(text)} chars, max {MAX_TEXT_CHARS})")
    text = apply_lexicon(text, lexicon)
    lowered = text.lower()
    lowered = expand_spoken_forms(lowered)
    spelled = "".join(_DIGIT_WORDS.get(ch, ch) for ch in lowered)
    # Apostrophes vanish (don't -> dont); hyphens become word gaps.
    spelled = spelled.replace("'", "").replace("-", " ")
    # Normalise whitespace first, so a tab/newline between words
    # survives as a space instead of gluing the words together.
    spelled = re.sub(r"\s+", " ", spelled)
    kept = re.sub(r"[^a-z .,?!]", "", spelled)
    normalised = re.sub(r"\s+", " ", kept).strip()
    if not re.search(r"[a-z]", normalised):
        raise ValueError("text has nothing speakable in it")
    return normalised


# --- Segment planning --------------------------------------------------


@dataclass(frozen=True)
class Segment:
    """One timed unit of speech: a letter, or a pause."""

    kind: str  # "vowel" | "voiced" | "fricative" | "pause"
    text: str
    duration_s: float
    formants: tuple[float, float, float]
    f0_factor: float
    # Relative loudness of this segment (1.0 = as planned). Prosody
    # transfer sets it from the source recording's energy contour;
    # plain synthesis leaves it at 1.0.
    energy: float = 1.0


def _sentence_ends(text: str) -> list[int]:
    """Indices of sentence-final punctuation marks in ``text``."""
    return [i for i, ch in enumerate(text) if ch in ".?!"]


def _plan_text(
    normalised: str,
    spec: SpeakerSpec,
    style: StylePreset,
    tempo: float = 1.0,
    pitch_factor: float = 1.0,
    energy: float = 1.0,
) -> list[Segment]:
    """Plan one already-normalised stretch of text.

    ``tempo`` divides every duration, ``pitch_factor`` multiplies
    the sentence contour and ``energy`` scales the segment loudness
    — the per-run delivery knobs SSML sets (see
    :func:`plan_ssml_segments`). Plain :func:`plan_segments` calls
    this with the defaults, so its output is unchanged.
    """
    ends = _sentence_ends(normalised)
    segments: list[Segment] = []
    # Position of each character inside its sentence, for the contour.
    sentence_start = 0
    for index, ch in enumerate(normalised):
        if ch in ".?!":
            duration = SENTENCE_PAUSE * style.pause_scale / style.tempo / tempo
            segments.append(Segment("pause", ch, duration, spec.formants, 1.0))
            sentence_start = index + 1
            continue
        if ch == ",":
            duration = COMMA_PAUSE * style.pause_scale / style.tempo / tempo
            segments.append(Segment("pause", ch, duration, spec.formants, 1.0))
            continue
        if ch == " ":
            duration = WORD_GAP / style.tempo / tempo
            segments.append(Segment("pause", ch, duration, spec.formants, 1.0))
            continue
        # Pitch contour: where are we inside the current sentence?
        sentence_end = next((e for e in ends if e >= index), len(normalised))
        span = max(sentence_end - sentence_start, 1)
        progress = (index - sentence_start) / span
        end_mark = normalised[sentence_end] if sentence_end < len(normalised) else "."
        if end_mark == "?":
            f0_factor = 1.0 + 0.25 * progress
        elif end_mark == ".":
            f0_factor = 1.0 - 0.15 * progress
        else:
            f0_factor = 1.0
        # A style widens or flattens the contour around 1.0.
        f0_factor = 1.0 + (f0_factor - 1.0) * style.pitch_range
        f0_factor *= pitch_factor
        if ch in VOWEL_FORMANTS:
            f1, f2 = VOWEL_FORMANTS[ch]
            formants = (f1, f2, spec.formants[2])
            duration = VOWEL_DURATION / style.tempo / tempo
            segments.append(Segment("vowel", ch, duration, formants, f0_factor, energy))
        elif ch in FRICATIVES:
            duration = FRICATIVE_DURATION / style.tempo / tempo
            segments.append(Segment("fricative", ch, duration, spec.formants, f0_factor, energy))
        else:
            duration = VOICED_CONSONANT_DURATION / style.tempo / tempo
            segments.append(Segment("voiced", ch, duration, spec.formants, f0_factor, energy))
    return segments


def plan_segments(
    text: str,
    spec: SpeakerSpec,
    style: StylePreset | str | None = None,
    lexicon: Lexicon | None = None,
) -> list[Segment]:
    """Turn normalised text into a timed segment plan.

    Each letter becomes a segment (vowels longer, fricatives noisy),
    spaces become short gaps, commas a medium pause and sentence ends
    a long one. The pitch contour is sentence-level: a declarative
    sentence drifts down to 0.85x by its final vowel, a question
    rises to 1.25x, and the contour is flat (1.0) for exclamations.

    A style (see :mod:`voice_studio.style`) reshapes the plan without
    touching the voice: ``tempo`` divides every duration, ``pause_scale``
    stretches the comma/sentence pauses, and ``pitch_range`` scales
    the contour's deviation from 1.0 — so ``neutral`` leaves the plan
    exactly as it was before styles existed.
    """
    normalised = normalize_text(text, lexicon=lexicon)
    style = parse_style(style)
    return _plan_text(normalised, spec, style)


def plan_ssml_segments(
    runs: list,
    spec: SpeakerSpec,
    style: StylePreset | str | None = None,
    lexicon: Lexicon | None = None,
) -> list[Segment]:
    """Plan SSML runs (:mod:`voice_studio.ssml`) into one segment plan.

    Each run is planned with its own tempo/pitch/energy, with its
    break pauses inserted around it. Runs are planned independently,
    so the sentence contour restarts at each run boundary — a break
    or a markup change is a natural place for the contour to reset.
    """
    from voice_studio.ssml import SsmlRun

    style = parse_style(style)
    segments: list[Segment] = []
    for run in runs:
        if not isinstance(run, SsmlRun):
            raise TypeError("runs must be SsmlRun objects from voice_studio.ssml")
        if run.break_before_s > 0:
            segments.append(Segment("pause", "", run.break_before_s, spec.formants, 1.0))
        if run.text:
            # The lexicon applies to each run's (already normalised)
            # text, so markup and pronunciations compose.
            run_text = apply_lexicon(run.text, lexicon)
            segments.extend(
                _plan_text(
                    run_text,
                    spec,
                    style,
                    tempo=run.tempo,
                    pitch_factor=run.pitch_factor,
                    energy=run.energy,
                )
            )
        if run.break_after_s > 0:
            segments.append(Segment("pause", "", run.break_after_s, spec.formants, 1.0))
    return segments


# --- Rendering ---------------------------------------------------------


def _render_segment(
    segment: Segment,
    f0: float,
    rng: np.random.Generator,
    sample_rate: int,
) -> np.ndarray:
    """Render one segment as float64 samples."""
    n_samples = max(1, int(segment.duration_s * sample_rate))
    t = np.arange(n_samples, dtype=np.float64) / sample_rate
    if segment.kind == "pause":
        return np.zeros(n_samples, dtype=np.float64)
    if segment.kind == "fricative":
        # Shaped noise: white noise with its slow wander removed, so
        # the energy sits high like a real /s/ or /f/.
        noise = rng.normal(0, 1.0, size=n_samples)
        smoothed = np.convolve(noise, np.ones(8) / 8.0, mode="same")
        burst = (noise - smoothed) * 0.35
        envelope = np.minimum(1.0, t / 0.01) * np.exp(-2.0 * t / max(t[-1], 1e-6))
        return burst * envelope * segment.energy
    harmonics = np.arange(1, N_HARMONICS + 1, dtype=np.float64)
    freqs = harmonics * f0
    weights = formant_weight(freqs, segment.formants) / harmonics
    phases = rng.uniform(0, 2 * np.pi, size=N_HARMONICS)
    voiced = (
        weights[:, None] * np.sin(2 * np.pi * freqs[:, None] * t[None, :] + phases[:, None])
    ).sum(axis=0)
    if segment.kind == "voiced":
        # Consonants are shorter and quieter than vowels.
        voiced *= 0.55
    envelope = np.minimum(1.0, t / 0.01) * np.exp(-1.5 * t / max(t[-1], 1e-6))
    return voiced * envelope * segment.energy


def render_segments(
    segments: list[Segment],
    adapted: SpeakerSpec,
    seed: int,
    sample_rate: int,
    pitch_shift: float = 1.0,
) -> np.ndarray:
    """Render a segment plan into float32 samples.

    Shared by :func:`speak` and by prosody transfer
    (:mod:`voice_studio.prosody`), so both render the same way: each
    segment gets a little deterministic pitch wander, and
    ``pitch_shift`` moves the whole voice by a constant factor
    (a speaking style's semitone shift).
    """
    rng = np.random.default_rng(seed)
    parts: list[np.ndarray] = []
    for segment in segments:
        # A little deterministic per-segment pitch wander, like the
        # syllable drift in synthesize_utterance.
        wander = float(rng.uniform(0.97, 1.03))
        f0 = adapted.base_f0 * pitch_shift * segment.f0_factor * wander
        parts.append(_render_segment(segment, f0, rng, sample_rate))
    return np.concatenate(parts).astype(np.float32)


@dataclass
class SpeakResult:
    """Spoken text plus the measurements that describe it."""

    samples: np.ndarray
    sample_rate: int
    text: str
    duration_s: float
    n_words: int
    mean_f0: float
    similarity: float
    adapted_spec: SpeakerSpec
    style: str = "neutral"
    ssml: bool = False
    effects: tuple[str, ...] = ()


def speak(
    text: str,
    model: VoiceModel,
    seed: int = 0,
    sample_rate: int = TARGET_SAMPLE_RATE,
    base_spec: SpeakerSpec = SPEAKER_A,
    style: StylePreset | str | None = None,
    ssml: bool = False,
    lexicon: Lexicon | None = None,
    effects: list[EffectSpec] | list[str] | list[dict] | None = None,
) -> SpeakResult:
    """Speak ``text`` in ``model``'s cloned voice.

    Adapts the base speaker to the model (pitch + formants), plans
    the segments with prosody, renders them, and measures the result
    against the model (mean F0 and embedding similarity). Raises
    ``ValueError`` for unspeakable or over-long text.

    ``style`` (a name or a :class:`~voice_studio.style.StylePreset`)
    changes the delivery — pitch shift, contour range, tempo, energy
    and pauses — without changing whose voice it is; ``None`` speaks
    neutral, exactly as before styles existed.

    ``ssml=True`` parses ``text`` as SSML-lite markup (see
    :mod:`voice_studio.ssml`): breaks, emphasis, prosody rate/pitch
    and say-as steer the delivery inside the text. With ``ssml=False``
    (the default) the text is spoken exactly as before — angle
    brackets are dropped by normalisation, never interpreted.

    ``lexicon`` (a :class:`~voice_studio.lexicon.Lexicon`) substitutes
    spoken spellings before planning, in both the plain and SSML
    paths; ``None`` speaks exactly as before.

    ``effects`` (a list of :class:`~voice_studio.effects.EffectSpec`,
    names, or dicts — echo/reverb/fade/loudness, see
    :mod:`voice_studio.effects`) post-processes the rendered audio in
    order, after peak normalisation; the measurements are taken on
    the effected audio, so a heavy echo or reverb honestly lowers
    the reported similarity. ``None`` speaks exactly as before.
    """
    style = parse_style(style)
    adapted = adapt_speaker_spec(base_spec, model, seed=seed, sample_rate=sample_rate)
    if ssml:
        from voice_studio.ssml import parse_ssml

        runs = parse_ssml(text)
        # Punctuation-only runs ("." after a closing tag) join onto
        # the previous word instead of floating as a separate token.
        normalised = re.sub(r"\s+([.,?!])", r"\1", " ".join(run.text for run in runs if run.text))
        segments = plan_ssml_segments(runs, adapted, style=style, lexicon=lexicon)
        if lexicon is not None:
            # The reported text is what was actually spoken.
            normalised = normalize_text(normalised, lexicon=lexicon)
    else:
        normalised = normalize_text(text, lexicon=lexicon)
        segments = plan_segments(normalised, adapted, style=style)
    # The style's pitch shift moves the whole voice by semitones.
    pitch_shift = 2.0 ** (style.pitch_shift_semitones / 12.0)
    samples = render_segments(segments, adapted, seed, sample_rate, pitch_shift)
    # Energy is a peak-level cue: the output peak tracks the style.
    peak = min(0.99, 0.9 * style.energy)
    samples = peak_normalize(samples, peak=peak)
    # Effects run after normalisation, in the order given; a bad
    # spec raises before any audio is returned.
    parsed_effects = parse_effects(effects)
    samples = apply_effects(samples, sample_rate, parsed_effects)
    mean_f0, _ = measure_voice(samples, sample_rate)
    similarity = float(cosine_similarity(embed_samples(samples, sample_rate), model.embedding))
    return SpeakResult(
        samples=samples,
        sample_rate=sample_rate,
        text=normalised,
        duration_s=len(samples) / sample_rate,
        n_words=len(normalised.split()),
        mean_f0=mean_f0,
        similarity=similarity,
        adapted_spec=adapted,
        style=style.name,
        ssml=ssml,
        effects=tuple(spec.name for spec in parsed_effects),
    )
