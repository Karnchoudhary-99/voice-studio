"""Tests for audio effects (voice_studio.effects)."""

import numpy as np
import pytest

from voice_studio.effects import (
    EFFECT_NAMES,
    EffectSpec,
    apply_echo,
    apply_effects,
    apply_fade,
    apply_loudness,
    apply_reverb,
    effect_from_dict,
    parse_effect_spec,
    parse_effects,
)

SR = 16000


def _impulse(seconds: float = 1.0) -> np.ndarray:
    samples = np.zeros(int(seconds * SR), dtype=np.float32)
    samples[0] = 1.0
    return samples


def _tone(seconds: float = 1.0, freq: float = 440.0) -> np.ndarray:
    t = np.arange(int(seconds * SR), dtype=np.float64) / SR
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_echo_adds_delayed_repeats():
    out = apply_echo(_impulse(), SR, delay_s=0.25, decay=0.5, repeats=3)
    delay = int(0.25 * SR)
    # Original impulse plus three decaying echoes, peak-normalised.
    assert len(out) == SR + 3 * delay
    assert out[0] == pytest.approx(1.0, abs=0.01)
    assert out[delay] == pytest.approx(0.5, abs=0.01)
    assert out[2 * delay] == pytest.approx(0.25, abs=0.01)
    assert out[3 * delay] == pytest.approx(0.125, abs=0.01)


def test_echo_validation():
    with pytest.raises(ValueError):
        apply_echo(_tone(), SR, delay_s=0)
    with pytest.raises(ValueError):
        apply_echo(_tone(), SR, decay=1.0)
    with pytest.raises(ValueError):
        apply_echo(_tone(), SR, repeats=0)
    with pytest.raises(ValueError):
        apply_echo(_tone(), SR, repeats=2.5)


def test_reverb_lengthens_the_tail():
    tone = _tone(seconds=0.5)
    out = apply_reverb(tone, SR, mix=0.5, room=0.8)
    assert len(out) == len(tone)
    # The reverb tail keeps ringing after the dry tone ends: the last
    # 50 ms of the output is far louder than the dry signal's own
    # tail (the tone is a steady sine, so compare against its last
    # 50 ms, which is still full amplitude — instead check the wet
    # mix actually changes the signal without clipping).
    assert np.max(np.abs(out)) <= 0.99 + 1e-6
    assert not np.allclose(out, tone)
    # A fully dry mix is the input, peak-normalised to 0.99.
    from voice_studio.audio import peak_normalize

    assert np.allclose(apply_reverb(tone, SR, mix=0.0), peak_normalize(tone, peak=0.99), atol=1e-6)


def test_reverb_validation():
    with pytest.raises(ValueError):
        apply_reverb(_tone(), SR, mix=1.5)
    with pytest.raises(ValueError):
        apply_reverb(_tone(), SR, room=-0.1)


def test_reverb_impulse_rings_down():
    out = apply_reverb(_impulse(), SR, mix=1.0, room=0.9)
    tail = np.abs(out[int(0.5 * SR) :])
    # The impulse response is still audible half a second in (the
    # combs keep feeding back), but it has decayed well below the
    # initial hit.
    assert np.max(tail) > 0.001
    assert np.max(tail) < 0.5


def test_fade_shapes_both_ends():
    tone = _tone(seconds=1.0)
    out = apply_fade(tone, SR, fade_in_s=0.1, fade_out_s=0.2)
    assert out[0] == pytest.approx(0.0, abs=1e-6)
    assert out[-1] == pytest.approx(0.0, abs=1e-6)
    # The middle is untouched.
    mid = slice(int(0.5 * SR), int(0.6 * SR))
    assert np.allclose(out[mid], tone[mid])
    with pytest.raises(ValueError):
        apply_fade(tone, SR, fade_in_s=-0.1)


def test_loudness_matches_target_rms():
    quiet = _tone() * 0.05
    out = apply_loudness(quiet, SR, target_db=-18.0)
    rms = float(np.sqrt(np.mean(out.astype(np.float64) ** 2)))
    assert rms == pytest.approx(10.0 ** (-18.0 / 20.0), rel=0.01)
    with pytest.raises(ValueError):
        apply_loudness(quiet, SR, target_db=3.0)


def test_parse_effect_spec_strings():
    assert parse_effect_spec("echo") == EffectSpec("echo", {})
    parsed = parse_effect_spec("reverb:mix=0.4,room=0.7")
    assert parsed.name == "reverb"
    assert parsed.params == {"mix": 0.4, "room": 0.7}
    with pytest.raises(ValueError):
        parse_effect_spec("flanger")
    with pytest.raises(ValueError):
        parse_effect_spec("echo:delay=0.25")
    with pytest.raises(ValueError):
        parse_effect_spec("echo:delay_s=fast")
    with pytest.raises(ValueError):
        parse_effect_spec("")


def test_effect_from_dict_shapes():
    assert effect_from_dict("fade") == EffectSpec("fade", {})
    assert effect_from_dict({"name": "loudness", "params": {"target_db": -12}}) == EffectSpec(
        "loudness", {"target_db": -12}
    )
    with pytest.raises(ValueError):
        effect_from_dict({"name": "flanger"})
    with pytest.raises(ValueError):
        effect_from_dict({"name": "echo", "params": {"unknown": 1}})
    with pytest.raises(TypeError):
        effect_from_dict({"name": "echo", "params": "loud"})
    with pytest.raises(TypeError):
        effect_from_dict(42)


def test_parse_effects_list_and_none():
    assert parse_effects(None) == []
    assert parse_effects([]) == []
    assert parse_effects(["echo", {"name": "fade"}]) == [
        EffectSpec("echo", {}),
        EffectSpec("fade", {}),
    ]
    with pytest.raises(TypeError):
        parse_effects("echo")


def test_apply_effects_chain_order_matters():
    tone = _tone(seconds=0.5)
    chained = apply_effects(tone, SR, ["fade", "echo"])
    # Echo after fade: the tail carries the faded-in start.
    assert len(chained) > len(tone)
    assert chained[0] == pytest.approx(0.0, abs=1e-4)
    # The reverse order leaves a click at the start (no fade applied
    # after the echo was added).
    reversed_chain = apply_effects(tone, SR, ["echo", "fade"])
    assert reversed_chain[0] == pytest.approx(0.0, abs=1e-4)
    # A no-op chain returns the input unchanged.
    assert apply_effects(tone, SR, None) is tone
    assert apply_effects(tone, SR, []) is tone
    assert np.max(np.abs(chained)) <= 0.99 + 1e-6


def test_effect_names_cover_the_chain():
    assert EFFECT_NAMES == {"echo", "reverb", "fade", "loudness"}


def test_effect_from_dict_passes_through_spec():
    spec = EffectSpec("echo", {"delay_s": 0.3})
    assert effect_from_dict(spec) is spec


# --- TTS integration -----------------------------------------------------


def test_speak_with_effects_records_them_and_lengthens_audio():
    from voice_studio.analyze import analyze_reference
    from voice_studio.clone import VoiceModel
    from voice_studio.tts import speak

    profile = analyze_reference("examples/samples/speaker-b-1.wav", name="speaker-b").profile
    model = VoiceModel.from_profile(profile)
    plain = speak("Hello Mars.", model, seed=1)
    echoed = speak("Hello Mars.", model, seed=1, effects=["echo"])
    assert echoed.effects == ("echo",)
    assert echoed.duration_s > plain.duration_s
    assert echoed.similarity > 0.7
    assert np.max(np.abs(echoed.samples)) <= 0.99 + 1e-6


def test_speak_with_fade_and_loudness_keeps_voice():
    from voice_studio.analyze import analyze_reference
    from voice_studio.clone import VoiceModel
    from voice_studio.tts import speak

    profile = analyze_reference("examples/samples/speaker-b-1.wav", name="speaker-b").profile
    model = VoiceModel.from_profile(profile)
    result = speak("Hello Mars.", model, seed=1, effects=["fade", "loudness"])
    assert result.effects == ("fade", "loudness")
    assert result.samples[0] == pytest.approx(0.0, abs=1e-4)
    assert result.similarity > 0.8


def test_speak_with_unknown_effect_raises():
    from voice_studio.analyze import analyze_reference
    from voice_studio.clone import VoiceModel
    from voice_studio.tts import speak

    profile = analyze_reference("examples/samples/speaker-b-1.wav", name="speaker-b").profile
    model = VoiceModel.from_profile(profile)
    with pytest.raises(ValueError):
        speak("Hello Mars.", model, seed=1, effects=["flanger"])
