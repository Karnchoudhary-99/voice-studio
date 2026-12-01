"""Tests for long-form narration: document parsing, word timings, rendering."""

import itertools

import numpy as np
import pytest

from voice_studio.analyze import analyze_reference
from voice_studio.audio import write_wav
from voice_studio.library import VoiceLibrary
from voice_studio.narration import (
    NarrationChapter,
    format_srt_timestamp,
    parse_narration_document,
    render_narration,
    to_srt,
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


# --- Rendering -----------------------------------------------------------


def test_render_two_chapters(library):
    document = parse_narration_document(DOCUMENT)
    result = render_narration(document, library)
    assert result.title == "Mars Log"
    assert result.n_chapters == 2
    assert result.n_words == 29
    assert result.duration_s > 0
    assert result.mean_similarity > 0.8
    first, second = result.chapters
    assert first.voice == "alice"
    assert first.style == "calm"
    assert second.voice == "bob"
    assert second.style == "excited"
    assert first.start_s == 0.0
    # The second chapter starts one chapter gap after the first ends.
    assert second.start_s == pytest.approx(first.start_s + first.duration_s + 1.0, abs=0.01)
    # The whole narration is the chapters plus the one gap between them.
    assert result.duration_s == pytest.approx(first.duration_s + second.duration_s + 1.0, abs=0.01)


def test_render_paragraph_gap(library):
    document = parse_narration_document(DOCUMENT)
    result = render_narration(document, library)
    first = result.chapters[0]
    assert len(first.paragraphs) == 2
    para1, para2 = first.paragraphs
    assert para2.start_s == pytest.approx(para1.start_s + para1.duration_s + 0.6, abs=0.01)
    assert para1.words, "paragraph keeps its word timings"
    assert para1.words[0].start_s == 0.0
    assert para1.words[0].word == "the"


def test_render_default_voice(library):
    document = parse_narration_document("## One\nHello there.\n")
    result = render_narration(document, library, default_voice="alice")
    assert result.chapters[0].voice == "alice"
    assert result.mean_similarity > 0.8


def test_render_chapter_without_voice_rejected(library):
    document = parse_narration_document("## One\nHello there.\n")
    with pytest.raises(ValueError, match="has no voice"):
        render_narration(document, library)


def test_render_unknown_voice_rejected(library):
    document = parse_narration_document("@voice carol\n## One\nHello there.\n")
    with pytest.raises(ValueError, match="not in the library"):
        render_narration(document, library)


def test_render_negative_gaps_rejected(library):
    document = parse_narration_document(DOCUMENT)
    with pytest.raises(ValueError, match="chapter_gap_s"):
        render_narration(document, library, chapter_gap_s=-0.5)
    with pytest.raises(ValueError, match="paragraph_gap_s"):
        render_narration(document, library, paragraph_gap_s=-0.5)


def test_render_deterministic(library):
    document = parse_narration_document(DOCUMENT)
    first = render_narration(document, library, seed=7)
    second = render_narration(document, library, seed=7)
    assert np.array_equal(first.samples, second.samples)


# --- SRT captions --------------------------------------------------------


def test_format_srt_timestamp():
    assert format_srt_timestamp(0) == "00:00:00,000"
    assert format_srt_timestamp(61.5) == "00:01:01,500"
    assert format_srt_timestamp(3661.234) == "01:01:01,234"
    with pytest.raises(ValueError, match="must not be negative"):
        format_srt_timestamp(-1)


def test_to_srt_one_entry_per_sentence(library):
    document = parse_narration_document(DOCUMENT)
    result = render_narration(document, library)
    srt = to_srt(result)
    entries = [block for block in srt.strip().split("\n\n") if block]
    # Chapter 1: 2 sentences + 1 sentence; chapter 2: 1 sentence.
    assert len(entries) == 4
    first = entries[0].splitlines()
    assert first[0] == "1"
    assert first[1].startswith("00:00:00,000 --> ")
    assert first[2] == "the dome lights came on at dawn."
    last = entries[-1].splitlines()
    assert last[0] == "4"
    assert last[2] == "dust rolled over the ridge like a red tide."
    # Timestamps never go backwards.
    starts = []
    for entry in entries:
        timestamp = entry.splitlines()[1]
        start = timestamp.split(" --> ")[0]
        hours, minutes, rest = start.split(":")
        secs, millis = rest.split(",")
        starts.append(int(hours) * 3600 + int(minutes) * 60 + int(secs) + int(millis) / 1000)
    assert starts == sorted(starts)
