"""Tests for long-form narration: document parsing, word timings, rendering."""

import itertools

import pytest

from voice_studio.analyze import analyze_reference
from voice_studio.audio import write_wav
from voice_studio.library import VoiceLibrary
from voice_studio.narration import (
    NarrationChapter,
    parse_narration_document,
    word_timings,
)
from voice_studio.synth import SPEAKER_A, SPEAKER_B, synthesize_utterance

SR = 16000

DOCUMENT = """\
# Mars Log
@voice alice
@style calm

## Chapter One: Arrival
The dome lights came on at dawn.
Nobody had slept.

A second paragraph, wrapped
onto two lines for the test.

## Chapter Two: The Storm
@voice bob
@style excited
Dust rolled over the ridge like a red tide.
"""


@pytest.fixture
def library(tmp_path):
    lib = VoiceLibrary(tmp_path / "library")
    for spec, seed, name in [(SPEAKER_A, 1, "alice"), (SPEAKER_B, 1, "bob")]:
        path = tmp_path / f"{name}.wav"
        samples = synthesize_utterance(spec, duration_s=3.0, seed=seed, sample_rate=SR)
        write_wav(str(path), samples, SR)
        lib.add(analyze_reference(str(path), name=name).profile)
    return lib


# --- Parser --------------------------------------------------------------


def test_parse_basic():
    document = parse_narration_document(DOCUMENT)
    assert document.title == "Mars Log"
    chapters = document.chapters
    assert len(chapters) == 2
    assert chapters[0] == NarrationChapter(
        title="Chapter One: Arrival",
        paragraphs=(
            "The dome lights came on at dawn. Nobody had slept.",
            "A second paragraph, wrapped onto two lines for the test.",
        ),
        voice="alice",
        style="calm",
    )
    assert chapters[1].title == "Chapter Two: The Storm"
    assert chapters[1].voice == "bob"
    assert chapters[1].style == "excited"
    assert chapters[1].paragraphs == ("Dust rolled over the ridge like a red tide.",)


def test_parse_comments_and_blank_lines_ignored():
    chapters = parse_narration_document(
        "#Notes\n#a comment line\n@voice alice\n\n## Only Chapter\nHello there.\n"
    ).chapters
    assert len(chapters) == 1
    assert chapters[0].title == "Only Chapter"
    assert chapters[0].voice == "alice"
    assert chapters[0].paragraphs == ("Hello there.",)


def test_parse_directive_before_first_chapter_applies_to_it():
    chapters = parse_narration_document("@voice alice\n## One\nHello.\n").chapters
    assert chapters[0].voice == "alice"


def test_parse_no_directive_leaves_voice_unset():
    chapters = parse_narration_document("## One\nHello.\n").chapters
    assert chapters[0].voice is None
    assert chapters[0].style == "neutral"


def test_parse_text_before_any_chapter_rejected():
    with pytest.raises(ValueError, match="before any chapter"):
        parse_narration_document("Hello there.\n## One\nHello.\n")


def test_parse_empty_heading_rejected():
    with pytest.raises(ValueError, match="no title"):
        parse_narration_document("## \nHello.\n")


def test_parse_chapter_without_paragraphs_rejected():
    with pytest.raises(ValueError, match="has no paragraphs"):
        parse_narration_document("## One\n## Two\nHello.\n")


def test_parse_malformed_directive_rejected():
    with pytest.raises(ValueError, match="malformed directive"):
        parse_narration_document("@voic alice\n## One\nHello.\n")


def test_parse_empty_document_rejected():
    with pytest.raises(ValueError, match="no chapters"):
        parse_narration_document("#just a comment\n")


def test_parse_non_string_rejected():
    with pytest.raises(TypeError, match="must be a string"):
        parse_narration_document(None)


# --- Word timings --------------------------------------------------------


def _model(library, name="alice"):
    from voice_studio.clone import VoiceModel

    return VoiceModel.from_profile(library.get(name).profile)


def test_word_timings_basic(library):
    timings = word_timings("Hello world.", _model(library))
    assert [timing.word for timing in timings] == ["hello", "world."]
    assert timings[0].start_s == 0.0
    assert timings[0].end_s > timings[0].start_s
    # The sentence pause after "world." is a gap, not part of the word.
    assert timings[1].start_s > timings[0].end_s
    assert timings[1].end_s > timings[1].start_s


def test_word_timings_match_spoken_audio(library):
    from voice_studio.tts import speak

    model = _model(library)
    text = "The dome lights came on at dawn."
    spoken = speak(text, model)
    timings = word_timings(text, model)
    assert len(timings) == len(text.split())
    # Every word ends before the audio does (the trailing sentence
    # pause is silence after the last word), and the words tile the
    # spoken stretch in order without overlaps.
    assert timings[-1].end_s < spoken.duration_s
    for first, second in itertools.pairwise(timings):
        assert first.end_s <= second.start_s


def test_word_timings_slow_style_is_longer(library):
    model = _model(library)
    neutral = word_timings("Hello world.", model, style="neutral")
    sad = word_timings("Hello world.", model, style="sad")
    assert sad[-1].end_s > neutral[-1].end_s


def test_word_timings_punctuation_only_token_skipped(library):
    timings = word_timings("Hello ... world.", _model(library))
    assert [timing.word for timing in timings] == ["hello", "world."]
    assert timings[1].start_s > timings[0].end_s


def test_word_timings_unspeakable_text_rejected(library):
    with pytest.raises(ValueError, match="nothing speakable"):
        word_timings("... !!!", _model(library))
