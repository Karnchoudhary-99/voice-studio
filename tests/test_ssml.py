"""Tests for the SSML-lite markup parser."""

import pytest

from voice_studio.ssml import SsmlRun, parse_ssml


def test_plain_text_is_one_neutral_run():
    runs = parse_ssml("Hello world.")
    assert runs == [SsmlRun(text="hello world.")]


def test_plain_text_is_normalised():
    assert parse_ssml("Call 911 now!")[0].text == "call nineoneone now!"


def test_break_time_ms_and_seconds():
    runs = parse_ssml("Wait <break time=\"500ms\"/> now <break time=\"1.5s\"/> later.")
    assert [run.text for run in runs] == ["wait", "now", "later."]
    assert runs[1].break_before_s == pytest.approx(0.5)
    assert runs[2].break_before_s == pytest.approx(1.5)


def test_break_strengths():
    runs = parse_ssml("a <break strength=\"weak\"/> b <break strength=\"x-strong\"/> c.")
    assert runs[1].break_before_s == pytest.approx(0.25)
    assert runs[2].break_before_s == pytest.approx(1.5)


def test_bare_break_is_medium():
    runs = parse_ssml("a <break/> b.")
    assert runs[1].break_before_s == pytest.approx(0.5)


def test_consecutive_breaks_add_up():
    runs = parse_ssml("a <break time=\"200ms\"/><break time=\"300ms\"/> b.")
    assert runs[1].break_before_s == pytest.approx(0.5)


def test_emphasis_levels():
    runs = parse_ssml(
        "<emphasis level=\"strong\">Listen</emphasis> "
        "<emphasis level=\"moderate\">carefully</emphasis> "
        "<emphasis level=\"reduced\">now</emphasis>."
    )
    assert runs[0].energy == pytest.approx(1.35)
    assert runs[0].pitch_factor == pytest.approx(2.0 ** (1.0 / 12.0))
    assert runs[1].energy == pytest.approx(1.15)
    assert runs[2].energy == pytest.approx(0.8)
    assert runs[2].pitch_factor < 1.0


def test_prosody_rate_and_pitch():
    runs = parse_ssml("<prosody rate=\"fast\" pitch=\"+2st\">Quick</prosody> now.")
    assert runs[0].tempo == pytest.approx(1.25)
    assert runs[0].pitch_factor == pytest.approx(2.0 ** (2.0 / 12.0))
    assert runs[1].tempo == pytest.approx(1.0)


def test_prosody_rate_percentage_and_named_pitch():
    runs = parse_ssml("<prosody rate=\"120%\" pitch=\"low\">Slow low</prosody>.")
    assert runs[0].tempo == pytest.approx(1.2)
    assert runs[0].pitch_factor == pytest.approx(2.0 ** (-2.0 / 12.0))


def test_nested_modifiers_multiply():
    runs = parse_ssml(
        "<prosody rate=\"slow\"><emphasis level=\"strong\">Slow loud</emphasis></prosody>."
    )
    assert runs[0].tempo == pytest.approx(0.8)
    assert runs[0].energy == pytest.approx(1.35)
    assert runs[0].pitch_factor == pytest.approx(2.0 ** (1.0 / 12.0))


def test_say_as_digits_spells_each_digit():
    runs = parse_ssml("Code <say-as interpret-as=\"digits\">123</say-as>.")
    assert runs[1].text == "one two three"


def test_say_as_characters_spells_each_letter():
    runs = parse_ssml("Say <say-as interpret-as=\"characters\">abc</say-as>.")
    assert runs[1].text == "a b c"


def test_say_as_cardinal_is_default_spelling():
    runs = parse_ssml("Room <say-as interpret-as=\"cardinal\">42</say-as>.")
    # Cardinal is the default spelling: digits run together, no spaces.
    assert runs[1].text == "fourtwo"


def test_sentence_and_paragraph_pauses():
    runs = parse_ssml("<s>First.</s> <p>Second para.</p> Third.")
    assert runs[0].break_after_s == pytest.approx(0.35)
    assert runs[1].break_after_s == pytest.approx(0.7)
    assert runs[2].break_after_s == pytest.approx(0.0)


def test_break_only_input_is_a_lone_pause_run():
    runs = parse_ssml("<break time=\"2s\"/>")
    assert runs == [SsmlRun(text="", break_after_s=2.0)]


@pytest.mark.parametrize(
    "bad",
    [
        "<foo>hi</foo>",
        "<emphasis>hi</prosody>",
        "<emphasis>hi",
        "<break time=\"5x\"/>hi",
        "<break time=\"1s\" strength=\"strong\"/>hi",
        "<break strength=\"mega\"/>hi",
        "<prosody rate=\"warp\">hi</prosody>",
        "<prosody rate=\"abc%\">hi</prosody>",
        "<prosody pitch=\"loud\">hi</prosody>",
        "<emphasis level=\"mega\">hi</emphasis>",
        "<say-as interpret-as=\"ordinal\">1st</say-as>",
        "<emphasis/>hi",
        "</break>hi",
        "<break foo=bar/>hi",
        "   ",
        "",
    ],
)
def test_bad_markup_raises(bad):
    with pytest.raises(ValueError):
        parse_ssml(bad)


def test_non_string_raises_type_error():
    with pytest.raises(TypeError):
        parse_ssml(42)


def test_over_long_input_raises():
    with pytest.raises(ValueError):
        parse_ssml("a" * 2001)


def test_punctuation_after_closing_tag_is_kept():
    # The period after </say-as> is its own text chunk; it must
    # survive as a pause run instead of being dropped.
    runs = parse_ssml("Code <say-as interpret-as=\"digits\">123</say-as>.")
    assert runs[-1].text == "."
    runs = parse_ssml("<emphasis level=\"strong\">Listen</emphasis>, now.")
    # The comma rides along with the following words in one chunk.
    assert runs[1].text == ", now."
    # A lone trailing comma is its own run.
    runs = parse_ssml("<emphasis level=\"strong\">Listen</emphasis>,")
    assert runs[-1].text == ","
