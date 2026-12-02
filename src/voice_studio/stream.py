"""Streaming text-to-speech synthesis: speak long text chunk by chunk.

:func:`speak` renders the whole text before returning anything, so a
long narration pays the full render cost up front. Streaming splits
the text into sentence-sized chunks and renders them one at a time:

1. :func:`split_text_chunks` splits normalised text into whole
   sentences (a chunk never cuts a sentence in half), capping each
   chunk at ``max_chars`` by splitting long sentences at word
   boundaries.
2. :func:`iter_speech_chunks` is a generator: it yields a
   :class:`SpeechChunk` per chunk as it is rendered, so the caller
   hears (or writes) the first sentence while later ones are still
   rendering. Each chunk is rendered with its own deterministic seed
   (``seed + chunk index``), so consuming chunk 0 never changes what
   chunk 1 sounds like, and re-iterating with the same seed
   reproduces the same audio.
3. :func:`speak_streamed` consumes the generator and returns a
   :class:`~voice_studio.tts.SpeakResult`, the same shape as
   :func:`~voice_studio.tts.speak` — the assembled audio, with the
   measurements taken on the whole utterance.

Each chunk gets its own sentence-level pitch contour (the contour
restarts at every chunk boundary, exactly as it restarts at every
sentence in :func:`~voice_studio.tts.speak`) and is peak-normalised
on its own, so chunk levels stay consistent. Audio effects are not
supported while streaming — echo and reverb need the whole
utterance to place their tails — so ``effects`` raises
``ValueError``; use :func:`~voice_studio.tts.speak` for effected
speech, or apply effects to the assembled result afterwards.
SSML markup is likewise not supported: stream plain text, or use
:func:`~voice_studio.tts.speak` with ``ssml=True``.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from voice_studio.audio import TARGET_SAMPLE_RATE, peak_normalize
from voice_studio.clone import VoiceModel, adapt_speaker_spec, measure_voice
from voice_studio.embedding import cosine_similarity, embed_samples
from voice_studio.lexicon import Lexicon
from voice_studio.style import StylePreset, parse_style
from voice_studio.synth import SPEAKER_A, SpeakerSpec
from voice_studio.tts import SpeakResult, normalize_text, plan_segments, render_segments

# A chunk holds whole sentences up to this many characters; a single
# sentence longer than the cap is split at word boundaries instead.
DEFAULT_MAX_CHUNK_CHARS = 240

# Sentence ends: '.', '!' or '?' followed by whitespace or the end
# of the string. The lookbehind keeps the punctuation on its sentence.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def split_text_chunks(text: str, max_chars: int = DEFAULT_MAX_CHUNK_CHARS) -> list[str]:
    """Split ``text`` into whole-sentence chunks of at most ``max_chars``.

    Sentences are never cut in half: short sentences are packed
    together until the cap is reached, and a single sentence longer
    than the cap is split at word boundaries (never mid-word).
    Raises ``ValueError`` for empty or over-long text, exactly like
    :func:`~voice_studio.tts.normalize_text`.
    """
    if max_chars < 1:
        raise ValueError(f"max_chars must be >= 1, got {max_chars}")
    normalised = normalize_text(text)
    sentences = [part.strip() for part in _SENTENCE_END.split(normalised) if part.strip()]
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if len(sentence) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_split_long_sentence(sentence, max_chars))
            continue
        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) > max_chars and current:
            chunks.append(current)
            current = sentence
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks


def _split_long_sentence(sentence: str, max_chars: int) -> list[str]:
    """Split one over-long sentence at word boundaries."""
    words = sentence.split()
    parts: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip() if current else word
        if len(candidate) > max_chars and current:
            parts.append(current)
            current = word
        else:
            current = candidate
    if current:
        parts.append(current)
    return parts


@dataclass
class SpeechChunk:
    """One rendered chunk of streamed speech."""

    index: int
    text: str
    samples: np.ndarray
    sample_rate: int
    duration_s: float
    start_s: float
    mean_f0: float
    similarity: float


def iter_speech_chunks(
    text: str,
    model: VoiceModel,
    seed: int = 0,
    sample_rate: int = TARGET_SAMPLE_RATE,
    base_spec: SpeakerSpec = SPEAKER_A,
    style: StylePreset | str | None = None,
    lexicon: Lexicon | None = None,
    max_chars: int = DEFAULT_MAX_CHUNK_CHARS,
    effects: list | None = None,
) -> Iterator[SpeechChunk]:
    """Yield :class:`SpeechChunk` values, one per sentence-sized chunk.

    Renders lazily: the first chunk is yielded before the second is
    rendered, so the caller can start playing or writing audio while
    the rest of the text is still being synthesised. ``seed`` is
    offset per chunk (``seed + index``), so each chunk is
    deterministic on its own. ``effects`` and SSML are not supported
    while streaming (see the module docstring); passing ``effects``
    raises ``ValueError``.
    """
    if effects:
        raise ValueError("effects are not supported while streaming; apply them afterwards")
    style = parse_style(style)
    adapted = adapt_speaker_spec(base_spec, model, seed=seed, sample_rate=sample_rate)
    normalised = normalize_text(text, lexicon=lexicon)
    chunks = split_text_chunks(normalised, max_chars=max_chars)
    pitch_shift = 2.0 ** (style.pitch_shift_semitones / 12.0)
    peak = min(0.99, 0.9 * style.energy)
    start_s = 0.0
    for index, chunk_text in enumerate(chunks):
        segments = plan_segments(chunk_text, adapted, style=style)
        samples = render_segments(segments, adapted, seed + index, sample_rate, pitch_shift)
        samples = peak_normalize(samples, peak=peak)
        mean_f0, _ = measure_voice(samples, sample_rate)
        similarity = float(cosine_similarity(embed_samples(samples, sample_rate), model.embedding))
        duration_s = len(samples) / sample_rate
        yield SpeechChunk(
            index=index,
            text=chunk_text,
            samples=samples,
            sample_rate=sample_rate,
            duration_s=duration_s,
            start_s=start_s,
            mean_f0=mean_f0,
            similarity=similarity,
        )
        start_s += duration_s


def speak_streamed(
    text: str,
    model: VoiceModel,
    seed: int = 0,
    sample_rate: int = TARGET_SAMPLE_RATE,
    base_spec: SpeakerSpec = SPEAKER_A,
    style: StylePreset | str | None = None,
    lexicon: Lexicon | None = None,
    max_chars: int = DEFAULT_MAX_CHUNK_CHARS,
) -> SpeakResult:
    """Speak ``text`` via streaming and return one assembled result.

    The audio is rendered chunk by chunk (see
    :func:`iter_speech_chunks`) and concatenated; the measurements
    are taken on the assembled utterance, exactly as
    :func:`~voice_studio.tts.speak` measures its single render — so
    the returned :class:`~voice_studio.tts.SpeakResult` is directly
    comparable with the non-streaming path.
    """
    style = parse_style(style)
    adapted = adapt_speaker_spec(base_spec, model, seed=seed, sample_rate=sample_rate)
    normalised = normalize_text(text, lexicon=lexicon)
    parts: list[np.ndarray] = []
    for chunk in iter_speech_chunks(
        normalised,
        model,
        seed=seed,
        sample_rate=sample_rate,
        base_spec=base_spec,
        style=style,
        lexicon=lexicon,
        max_chars=max_chars,
    ):
        parts.append(chunk.samples)
    samples = np.concatenate(parts).astype(np.float32)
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
        ssml=False,
        effects=(),
    )
