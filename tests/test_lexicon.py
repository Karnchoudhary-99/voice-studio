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
    with pytest.raises(ValueError):
        Lexicon.from_dict({"version": 1, "entries": ["sql"]})
    with pytest.raises(ValueError):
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
