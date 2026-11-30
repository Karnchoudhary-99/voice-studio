"""Tests for speaking-style presets (style.py)."""

import pytest

from voice_studio.style import STYLES, StylePreset, list_styles, parse_style


def test_list_styles_has_the_six_builtins():
    assert list_styles() == ["neutral", "happy", "excited", "sad", "angry", "calm"]


def test_parse_style_none_is_neutral():
    assert parse_style(None) == STYLES["neutral"]


def test_parse_style_name_is_case_insensitive_and_trims():
    assert parse_style("  HAPPY ") == STYLES["happy"]
    assert parse_style("Sad") == STYLES["sad"]


def test_parse_style_preset_passes_through():
    preset = STYLES["calm"]
    assert parse_style(preset) is preset


def test_parse_style_unknown_name_raises_with_known_list():
    with pytest.raises(ValueError, match="unknown speaking style"):
        parse_style("robotic")
    with pytest.raises(ValueError, match="neutral"):
        parse_style("robotic")


def test_parse_style_wrong_type_raises():
    with pytest.raises(TypeError):
        parse_style(3)  # type: ignore[arg-type]


def test_neutral_preset_is_the_identity():
    neutral = STYLES["neutral"]
    assert neutral.pitch_shift_semitones == 0.0
    assert neutral.pitch_range == 1.0
    assert neutral.tempo == 1.0
    assert neutral.energy == 1.0
    assert neutral.pause_scale == 1.0


def test_all_presets_have_sane_knobs():
    for preset in STYLES.values():
        assert isinstance(preset, StylePreset)
        assert preset.name
        assert preset.description
        assert preset.pitch_range > 0
        assert preset.tempo > 0
        assert 0 < preset.energy <= 1.5
        assert preset.pause_scale > 0
        assert -12 <= preset.pitch_shift_semitones <= 12


def test_styles_pull_in_opposite_directions():
    # Sad is lower, slower and quieter; excited is higher, faster, louder.
    sad, excited = STYLES["sad"], STYLES["excited"]
    assert sad.pitch_shift_semitones < 0 < excited.pitch_shift_semitones
    assert sad.tempo < 1.0 < excited.tempo
    assert sad.energy < 1.0 < excited.energy
    assert sad.pause_scale > 1.0 > excited.pause_scale
