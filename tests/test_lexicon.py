"""Tests for the pronunciation lexicon (voice_studio.lexicon)."""

import json

import pytest

from voice_studio.lexicon import (
    LEXICON_FORMAT_VERSION,
    Lexicon,
    apply_lexicon,
    load_lexicon,
    save_lexicon,
)


def test_apply_substitutes_case_insensitively():
    lex = Lexicon(entries={"sql": "sequel", "muse": "myooz"})
    assert apply_lexicon("I know SQL and Muse.", lex) == "I know sequel and myooz."
    assert apply_lexicon("SQL SQL sql", lex) == "sequel sequel sequel"


def test_apply_respects_word_boundaries():
    lex = Lexicon(entries={"sql": "sequel"})
    # "SQL" inside "MySQL" must not fire.
    assert apply_lexicon("MySQL and SQL", lex) == "MySQL and sequel"


def test_apply_prefers_longest_phrase():
    lex = Lexicon(entries={"york": "york", "new york": "new yawk"})
    assert apply_lexicon("New York", lex) == "new yawk"
    assert apply_lexicon("York", lex) == "york"


def test_apply_none_or_empty_is_identity():
    assert apply_lexicon("Hello world", None) == "Hello world"
    assert apply_lexicon("Hello world", Lexicon()) == "Hello world"


def test_apply_rejects_non_string():
    with pytest.raises(TypeError):
        apply_lexicon(42, Lexicon(entries={"a": "b"}))


def test_key_normalisation_and_validation():
    lex = Lexicon(entries={"  SQL  ": "Sequel"})
    assert lex.entries == {"sql": "sequel"}
    assert "SQL" in lex
    assert lex.lookup("sql") == "sequel"
    assert lex.lookup("missing") is None
    with pytest.raises(ValueError):
        Lexicon(entries={"sql2": "sequel"})
    with pytest.raises(ValueError):
        Lexicon(entries={"": "sequel"})
    with pytest.raises(ValueError):
        Lexicon(entries={"sql": ""})
    with pytest.raises(ValueError):
        Lexicon(entries={"sql": "123"})
    with pytest.raises(ValueError):
        Lexicon(entries={"sql": "see-you-later"})


def test_add_remove_round_trip():
    lex = Lexicon()
    lex.add("GIF", "jif")
    assert lex.lookup("gif") == "jif"
    lex.add("gif", "gif")  # replacing an entry is allowed
    assert lex.lookup("gif") == "gif"
    assert lex.remove("GIF") is True
    assert lex.remove("gif") is False
    assert len(lex) == 0


def test_from_dict_validation():
    lex = Lexicon.from_dict({"version": 1, "entries": {"nasa": "nassa"}})
    assert lex.lookup("NASA") == "nassa"
    # Version defaults to the current format when omitted.
    assert Lexicon.from_dict({"entries": {}}).to_dict()["version"] == LEXICON_FORMAT_VERSION
    with pytest.raises(ValueError):
        Lexicon.from_dict({"version": 99, "entries": {}})
    with pytest.raises(TypeError):
        Lexicon.from_dict({"version": 1, "entries": ["sql"]})
    with pytest.raises(TypeError):
        Lexicon.from_dict(["not", "an", "object"])


def test_save_load_round_trip(tmp_path):
    path = tmp_path / "sub" / "lexicon.json"
    lex = Lexicon(entries={"sql": "sequel", "new york": "new yawk"})
    save_lexicon(lex, path)
    loaded = load_lexicon(path)
    assert loaded.entries == lex.entries
    assert json.loads(path.read_text())["version"] == LEXICON_FORMAT_VERSION


def test_apostrophe_keys():
    lex = Lexicon(entries={"o'clock": "oh clock"})
    assert apply_lexicon("It is five o'clock.", lex) == "It is five oh clock."


# --- TTS integration -----------------------------------------------------


def test_normalize_applies_lexicon():
    from voice_studio.tts import normalize_text

    lex = Lexicon(entries={"sql": "sequel"})
    assert normalize_text("I know SQL.", lex) == "i know sequel."
    # No lexicon: the letters are spoken as-is.
    assert normalize_text("I know SQL.") == "i know sql."


def test_plan_segments_use_lexicon_spelling():
    from voice_studio.synth import SPEAKER_A
    from voice_studio.tts import plan_segments

    lex = Lexicon(entries={"sql": "sequel"})
    letters = "".join(s.text for s in plan_segments("SQL", SPEAKER_A, lexicon=lex))
    assert letters == "sequel"


def test_speak_reports_lexicon_text_and_longer_audio(model_b=None):
    from voice_studio.clone import VoiceModel
    from voice_studio.analyze import analyze_reference
    from voice_studio.tts import speak

    profile = analyze_reference("examples/samples/speaker-b-1.wav", name="speaker-b").profile
    model = VoiceModel.from_profile(profile)
    lex = Lexicon(entries={"sql": "sequel"})
    plain = speak("SQL", model, seed=1)
    with_lex = speak("SQL", model, seed=1, lexicon=lex)
    assert plain.text == "sql"
    assert with_lex.text == "sequel"
    # "sequel" (6 letters) renders longer than "sql" (3 letters).
    assert with_lex.duration_s > plain.duration_s
    assert with_lex.similarity > 0.8


def test_speak_ssml_with_lexicon():
    from voice_studio.clone import VoiceModel
    from voice_studio.analyze import analyze_reference
    from voice_studio.tts import speak

    profile = analyze_reference("examples/samples/speaker-b-1.wav", name="speaker-b").profile
    model = VoiceModel.from_profile(profile)
    lex = Lexicon(entries={"sql": "sequel"})
    result = speak(
        'I know <emphasis level="strong">SQL</emphasis>.', model, seed=1, ssml=True, lexicon=lex
    )
    assert "sequel" in result.text
    assert "sql" not in result.text.replace("sequel", "")
