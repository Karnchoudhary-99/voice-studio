"""Tests for text-to-speech synthesis (tts.py)."""

import numpy as np
import pytest

from voice_studio.analyze import analyze_reference
from voice_studio.clone import VoiceModel
from voice_studio.synth import SPEAKER_A, SPEAKER_B
from voice_studio.tts import (
    MAX_TEXT_CHARS,
    normalize_text,
    plan_segments,
    plan_ssml_segments,
    speak,
)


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


def test_normalize_expands_structured_forms():
    assert normalize_text("Meet on Dec 3, 2026 at 3:45 pm.") == (
        "meet on december third twenty twenty six at three forty five p m."
    )
    assert normalize_text("It costs $12.50.") == "it costs twelve dollars fifty cents."
    assert normalize_text("She came 2nd in 2026.") == "she came second in twenty twenty six."
    assert normalize_text("Ask Dr. Smith at No. 5.") == "ask doctor smith at number five."


def test_normalize_keeps_per_digit_reading_for_bare_numbers():
    # Codes and phone numbers still spell digit by digit, glued
    # together exactly as before ("42" -> "fourtwo").
    assert normalize_text("Call 911") == "call nineoneone"
    assert normalize_text("Room 101") == "room onezeroone"


@pytest.mark.parametrize("bad", ["", "   ", "...", "?!?!", "### --- ###"])
def test_normalize_rejects_unspeakable_text(bad):
    with pytest.raises(ValueError):
        normalize_text(bad)


def test_normalize_rejects_non_string_and_overlong():
    with pytest.raises(TypeError):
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


# --- Speaking styles ---------------------------------------------------


def test_plan_neutral_style_is_unchanged():
    plain = plan_segments("hello, world.", SPEAKER_A)
    styled = plan_segments("hello, world.", SPEAKER_A, style="neutral")
    assert [(s.kind, s.text, s.duration_s, s.f0_factor) for s in plain] == [
        (s.kind, s.text, s.duration_s, s.f0_factor) for s in styled
    ]


def test_plan_tempo_shortens_segments():
    text = "hello world"
    neutral = plan_segments(text, SPEAKER_A)
    fast = plan_segments(text, SPEAKER_A, style="excited")
    slow = plan_segments(text, SPEAKER_A, style="sad")
    total = lambda segs: sum(s.duration_s for s in segs)
    assert total(fast) < total(neutral) < total(slow)
    # Excited tempo 1.3 and sad tempo 0.8 scale the letter durations.
    assert total(fast) == pytest.approx(total(neutral) / 1.3, rel=0.02)
    assert total(slow) == pytest.approx(total(neutral) / 0.8, rel=0.02)


def test_plan_pause_scale_stretches_sentence_pauses():
    text = "hi. bye."
    neutral = plan_segments(text, SPEAKER_A)
    sad = plan_segments(text, SPEAKER_A, style="sad")
    pauses = lambda segs: [s for s in segs if s.kind == "pause" and s.text == "."]
    for plain, styled in zip(pauses(neutral), pauses(sad)):
        # Sad pauses are 1.6x, then divided by the 0.8 tempo: 2.0x total.
        assert styled.duration_s == pytest.approx(plain.duration_s * 2.0, rel=1e-9)


def test_plan_pitch_range_widens_the_question_rise():
    neutral = plan_segments("is it?", SPEAKER_A)
    excited = plan_segments("is it?", SPEAKER_A, style="excited")
    calm = plan_segments("is it?", SPEAKER_A, style="calm")
    last_vowel = lambda segs: [s for s in segs if s.kind == "vowel"][-1]
    assert last_vowel(excited).f0_factor > last_vowel(neutral).f0_factor
    assert last_vowel(calm).f0_factor < last_vowel(neutral).f0_factor
    # Excited range 2.0 doubles the rise above 1.0.
    rise = last_vowel(neutral).f0_factor - 1.0
    assert last_vowel(excited).f0_factor == pytest.approx(1.0 + 2.0 * rise, rel=1e-9)


def test_plan_unknown_style_raises():
    with pytest.raises(ValueError, match="unknown speaking style"):
        plan_segments("hello", SPEAKER_A, style="robotic")


def test_speak_style_changes_pitch_and_duration(model_b):
    text = "hello world, this is a test"
    neutral = speak(text, model_b)
    happy = speak(text, model_b, style="happy")
    sad = speak(text, model_b, style="sad")
    assert happy.style == "happy"
    assert sad.style == "sad"
    # Happy shifts pitch up ~2 semitones, sad shifts it down; the
    # measured mean F0 shows most of the shift (the whole-clip
    # tracker and the sentence contour dilute it a little).
    assert happy.mean_f0 > neutral.mean_f0 * 1.05
    assert sad.mean_f0 < neutral.mean_f0 * 0.95
    # Happy is faster, sad is slower.
    assert happy.duration_s < neutral.duration_s < sad.duration_s


def test_speak_style_energy_moves_peak_level(model_b):
    text = "hello world"
    loud = speak(text, model_b, style="excited")
    quiet = speak(text, model_b, style="sad")
    assert np.max(np.abs(loud.samples)) > np.max(np.abs(quiet.samples))
    assert np.max(np.abs(loud.samples)) == pytest.approx(0.99, abs=0.02)
    assert np.max(np.abs(quiet.samples)) == pytest.approx(0.63, abs=0.02)


def test_speak_style_keeps_the_voice(model_b):
    # A style changes delivery, not identity: similarity stays high.
    for style in ("happy", "sad", "angry", "calm", "excited"):
        result = speak("hello world, this is a test", model_b, style=style)
        assert result.similarity > 0.75, style


def test_speak_accepts_a_preset_object(model_b):
    from voice_studio.style import STYLES

    result = speak("hello world", model_b, style=STYLES["calm"])
    assert result.style == "calm"
    assert result.duration_s > speak("hello world", model_b).duration_s


# --- SSML planning and speaking -------------------------------------------


def test_plan_ssml_break_adds_silence():
    from voice_studio.ssml import parse_ssml

    segments = plan_ssml_segments(parse_ssml('Wait <break time="1s"/> now.'), SPEAKER_A)
    pauses = [s for s in segments if s.kind == "pause" and s.text == ""]
    assert len(pauses) == 1
    assert pauses[0].duration_s == pytest.approx(1.0)


def test_plan_ssml_prosody_scales_durations_and_pitch():
    from voice_studio.ssml import parse_ssml

    segments = plan_ssml_segments(
        parse_ssml('<prosody rate="fast" pitch="+2st">ab</prosody>'), SPEAKER_A
    )
    plain = plan_segments("ab", SPEAKER_A)
    assert segments[0].duration_s < plain[0].duration_s
    assert segments[0].f0_factor > plain[0].f0_factor


def test_plan_ssml_emphasis_sets_energy():
    from voice_studio.ssml import parse_ssml

    segments = plan_ssml_segments(
        parse_ssml('<emphasis level="strong">ab</emphasis> cd.'), SPEAKER_A
    )
    assert segments[0].energy == pytest.approx(1.35)
    # The unmarked "cd" keeps unit energy.
    assert segments[-2].energy == pytest.approx(1.0)


def test_plan_ssml_rejects_non_runs():
    with pytest.raises(TypeError):
        plan_ssml_segments(["not a run"], SPEAKER_A)


def test_speak_ssml_break_lengthens_output(model_b):
    plain = speak("Wait for it. Now go.", model_b)
    marked = speak('Wait for it. <break time="1s"/> Now go.', model_b, ssml=True)
    assert marked.ssml is True
    # The 1s break replaces the 0.06s word gap it sits on.
    assert marked.duration_s == pytest.approx(plain.duration_s + 0.94, abs=0.05)
    assert marked.similarity > 0.8


def test_speak_ssml_prosody_rate_changes_duration(model_b):
    text = '<prosody rate="x-fast">Quick brown fox.</prosody>'
    fast = speak(text, model_b, ssml=True)
    slow = speak(text.replace("x-fast", "x-slow"), model_b, ssml=True)
    assert fast.duration_s < slow.duration_s * 0.5
    assert fast.similarity > 0.8 and slow.similarity > 0.8


def test_speak_ssml_emphasis_raises_relative_loudness(model_b):
    # speak() peak-normalises the whole clip, so emphasis shows up
    # as relative loudness: the emphasised word is louder than the
    # same word spoken plain inside an otherwise identical sentence.
    marked = speak('<emphasis level="strong">Listen</emphasis> now.', model_b, ssml=True)
    plain = speak("Listen now.", model_b)
    # First word is ~6 letters at ~0.1s each: compare the first 0.5s.
    n = int(0.5 * 16000)
    marked_rms = float(np.sqrt(np.mean(marked.samples[:n] ** 2)))
    plain_rms = float(np.sqrt(np.mean(plain.samples[:n] ** 2)))
    assert marked_rms > plain_rms


def test_speak_ssml_say_as_digits(model_b):
    result = speak('Code <say-as interpret-as="digits">123</say-as>.', model_b, ssml=True)
    assert result.text == "code one two three."
    assert result.n_words == 4


def test_speak_ssml_bad_markup_raises(model_b):
    with pytest.raises(ValueError):
        speak("<emphasis>oops</prosody>", model_b, ssml=True)


def test_speak_without_ssml_ignores_angle_brackets(model_b):
    # Default path: tags are dropped by normalisation, never parsed.
    result = speak('Hello <break time="1s"/> world.', model_b)
    assert result.ssml is False
    assert result.text == "hello break timeones world."
