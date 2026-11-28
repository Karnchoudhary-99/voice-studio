"""Tests for text-to-speech synthesis (tts.py)."""

import numpy as np
import pytest

from voice_studio.analyze import analyze_reference
from voice_studio.clone import VoiceModel
from voice_studio.tts import (
    MAX_TEXT_CHARS,
    normalize_text,
    plan_segments,
    speak,
)
from voice_studio.synth import SPEAKER_A, SPEAKER_B


@pytest.fixture(scope="module")
def model_b() -> VoiceModel:
    profile = analyze_reference("examples/samples/speaker-b-1.wav", name="speaker-b").profile
    return VoiceModel.from_profile(profile)


# --- Text normalisation ------------------------------------------------


def test_normalize_lowercases_and_spells_digits():
    assert normalize_text("Hello, World! 42") == "hello, world! fourtwo"


def test_normalize_drops_unsupported_chars_and_collapses_space():
    assert normalize_text("  Hi\tthere — you!  ") == "hi there you!"


def test_normalize_apostrophe_and_hyphen():
    assert normalize_text("Don't stop-believing") == "dont stop believing"


@pytest.mark.parametrize("bad", ["", "   ", "...", "?!?!", "### --- ###"])
def test_normalize_rejects_unspeakable_text(bad):
    with pytest.raises(ValueError):
        normalize_text(bad)


def test_normalize_rejects_non_string_and_overlong():
    with pytest.raises(ValueError):
        normalize_text(42)
    with pytest.raises(ValueError):
        normalize_text("a" * (MAX_TEXT_CHARS + 1))


# --- Segment planning --------------------------------------------------


def test_plan_vowels_longer_than_consonants():
    segments = plan_segments("ab", SPEAKER_A)
    kinds = {s.text: s for s in segments}
    assert kinds["a"].duration_s > kinds["b"].duration_s
    assert kinds["a"].kind == "vowel"
    assert kinds["b"].kind == "voiced"


def test_plan_fricative_is_noise():
    segments = plan_segments("s", SPEAKER_A)
    assert segments[0].kind == "fricative"


def test_plan_pauses_grow_with_punctuation():
    segments = plan_segments("a, b. c", SPEAKER_A)
    by_text = {s.text: s for s in segments}
    assert by_text[","].duration_s > by_text[" "].duration_s
    assert by_text["."].duration_s > by_text[","].duration_s


def test_plan_question_rises_and_statement_falls():
    question = [s for s in plan_segments("are you?", SPEAKER_A) if s.kind == "vowel"]
    statement = [s for s in plan_segments("are you.", SPEAKER_A) if s.kind == "vowel"]
    assert question[-1].f0_factor > question[0].f0_factor
    assert statement[-1].f0_factor < statement[0].f0_factor


def test_plan_is_deterministic():
    first = plan_segments("Hello world, are you there?", SPEAKER_B)
    second = plan_segments("Hello world, are you there?", SPEAKER_B)
    assert first == second


# --- Speech rendering --------------------------------------------------


def test_speak_is_deterministic(model_b):
    first = speak("hello world", model_b)
    second = speak("hello world", model_b)
    assert np.array_equal(first.samples, second.samples)


def test_speak_duration_grows_with_text(model_b):
    short = speak("hi", model_b)
    long = speak("hello world, this is a much longer sentence to speak", model_b)
    assert long.duration_s > short.duration_s
    assert long.n_words > short.n_words


def test_speak_pitch_tracks_model(model_b):
    result = speak("hello world, this is a test", model_b)
    assert abs(result.mean_f0 - model_b.mean_f0) / model_b.mean_f0 < 0.15


def test_speak_similarity_to_reference(model_b):
    result = speak("hello world, this is a test", model_b)
    assert result.similarity > 0.8


def test_speak_output_is_bounded_audio(model_b):
    result = speak("hello", model_b)
    assert result.sample_rate == 16000
    assert len(result.samples) == int(result.duration_s * 16000)
    assert np.max(np.abs(result.samples)) <= 1.0


def test_speak_rejects_unspeakable_text(model_b):
    with pytest.raises(ValueError):
        speak("...", model_b)


def test_speak_different_seed_changes_phases(model_b):
    first = speak("hello world", model_b, seed=0)
    second = speak("hello world", model_b, seed=7)
    assert not np.array_equal(first.samples, second.samples)
    assert first.duration_s == second.duration_s
