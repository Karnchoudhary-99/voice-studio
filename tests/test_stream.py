"""Tests for streaming synthesis (stream.py)."""

import itertools

import numpy as np
import pytest

from voice_studio.analyze import analyze_reference
from voice_studio.clone import VoiceModel
from voice_studio.stream import (
    DEFAULT_MAX_CHUNK_CHARS,
    iter_speech_chunks,
    speak_streamed,
    split_text_chunks,
)
from voice_studio.tts import MAX_TEXT_CHARS, speak

TEXT = (
    "Hello world, this is voice cloning on Mars. "
    "Can you hear me now? "
    "The red planet sings in a low voice."
)


@pytest.fixture(scope="module")
def model_b() -> VoiceModel:
    profile = analyze_reference("examples/samples/speaker-b-1.wav", name="speaker-b").profile
    return VoiceModel.from_profile(profile)


# --- Chunk splitting ---------------------------------------------------


def test_split_keeps_sentences_whole():
    chunks = split_text_chunks(TEXT, max_chars=50)
    assert chunks == [
        "hello world, this is voice cloning on mars.",
        "can you hear me now?",
        "the red planet sings in a low voice.",
    ]


def test_split_packs_short_sentences_by_default():
    # With the default 240-char cap the whole text is one chunk.
    assert split_text_chunks(TEXT) == [
        (
            "hello world, this is voice cloning on mars. "
            "can you hear me now? "
            "the red planet sings in a low voice."
        )
    ]


def test_split_packs_short_sentences_to_the_cap():
    chunks = split_text_chunks("One. Two. Three. Four. Five.", max_chars=12)
    assert chunks == ["one. two.", "three. four.", "five."]


def test_split_long_sentence_at_word_boundaries():
    sentence = " ".join(["word"] * 60) + "."
    chunks = split_text_chunks(sentence, max_chars=50)
    assert len(chunks) > 1
    assert all(len(chunk) <= 50 for chunk in chunks)
    assert " ".join(chunks) == sentence.lower().rstrip(".") + "."
    assert all("word" in chunk for chunk in chunks)


def test_split_rejects_empty_and_overlong():
    with pytest.raises(ValueError):
        split_text_chunks("")
    with pytest.raises(ValueError):
        split_text_chunks("a" * (MAX_TEXT_CHARS + 1))
    with pytest.raises(ValueError):
        split_text_chunks("Hello.", max_chars=0)


def test_split_default_cap():
    assert DEFAULT_MAX_CHUNK_CHARS == 240


# --- Streaming generator -----------------------------------------------


def test_chunks_cover_the_text_in_order(model_b):
    chunks = list(iter_speech_chunks(TEXT, model_b, max_chars=50))
    assert len(chunks) == 3
    assert [chunk.index for chunk in chunks] == [0, 1, 2]
    assert " ".join(chunk.text for chunk in chunks) == (
        "hello world, this is voice cloning on mars. "
        "can you hear me now? "
        "the red planet sings in a low voice."
    )
    assert chunks[0].start_s == pytest.approx(0.0)
    for prev, chunk in itertools.pairwise(chunks):
        assert chunk.start_s == pytest.approx(prev.start_s + prev.duration_s)


def test_chunks_are_real_audio_in_the_cloned_voice(model_b):
    chunks = list(iter_speech_chunks(TEXT, model_b))
    for chunk in chunks:
        assert chunk.samples.dtype == np.float32
        assert chunk.duration_s > 0
        assert 100 < chunk.mean_f0 < 300
        assert chunk.similarity > 0.5
        assert np.max(np.abs(chunk.samples)) <= 1.0


def test_streaming_is_lazy(model_b):
    generator = iter_speech_chunks(TEXT, model_b)
    first = next(generator)
    assert first.index == 0
    assert first.text.startswith("hello world")


def test_streaming_is_deterministic(model_b):
    first = list(iter_speech_chunks(TEXT, model_b, seed=7))
    second = list(iter_speech_chunks(TEXT, model_b, seed=7))
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a.samples, b.samples)


def test_chunk_audio_does_not_depend_on_earlier_chunks(model_b):
    # Chunk 1 of the full run must equal the same sentence rendered
    # on its own with the same adapted voice (seed 3) and the same
    # per-chunk render seed (seed + index = 4): a streaming consumer
    # can render any chunk without rendering the ones before it.
    from voice_studio.audio import peak_normalize
    from voice_studio.clone import adapt_speaker_spec
    from voice_studio.synth import SPEAKER_A
    from voice_studio.tts import plan_segments, render_segments

    full = list(iter_speech_chunks(TEXT, model_b, seed=3, max_chars=50))
    adapted = adapt_speaker_spec(SPEAKER_A, model_b, seed=3)
    segments = plan_segments(full[1].text, adapted)
    samples = peak_normalize(render_segments(segments, adapted, 4, 16000, 1.0), peak=0.9)
    np.testing.assert_array_equal(full[1].samples, samples.astype(np.float32))


def test_streaming_rejects_effects_and_empty_text(model_b):
    with pytest.raises(ValueError):
        list(iter_speech_chunks(TEXT, model_b, effects=["echo"]))
    with pytest.raises(ValueError):
        list(iter_speech_chunks("", model_b))
    with pytest.raises(ValueError):
        list(iter_speech_chunks("a" * (MAX_TEXT_CHARS + 1), model_b))


def test_streaming_honours_style(model_b):
    calm = list(iter_speech_chunks("Hello world, this is Mars.", model_b, style="calm"))
    excited = list(iter_speech_chunks("Hello world, this is Mars.", model_b, style="excited"))
    assert calm[0].duration_s > excited[0].duration_s


# --- Assembled result --------------------------------------------------


def test_speak_streamed_matches_speak(model_b):
    streamed = speak_streamed(TEXT, model_b)
    plain = speak(TEXT, model_b)
    assert streamed.text == plain.text
    assert streamed.n_words == plain.n_words
    assert streamed.duration_s == pytest.approx(plain.duration_s, rel=0.05)
    assert streamed.mean_f0 == pytest.approx(plain.mean_f0, rel=0.1)
    assert streamed.similarity == pytest.approx(plain.similarity, abs=0.1)
    assert streamed.style == "neutral"
    assert streamed.ssml is False
    assert streamed.effects == ()


def test_speak_streamed_single_sentence_is_one_chunk(model_b):
    result = speak_streamed("Hello world.", model_b)
    chunks = list(iter_speech_chunks("Hello world.", model_b))
    assert len(chunks) == 1
    np.testing.assert_array_equal(result.samples, chunks[0].samples)
