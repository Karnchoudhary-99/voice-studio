"""Tests for few-shot voice cloning (clone.py)."""

import numpy as np
import pytest

from voice_studio.analyze import analyze_reference
from voice_studio.audio import frame_signal
from voice_studio.clone import (
    VoiceModel,
    clamp_pitch_ratio,
    clone_utterance,
    clone_voice,
    measure_voice,
    pitch_shift,
    spectral_tilt,
)
from voice_studio.embedding import cosine_similarity, embed_samples
from voice_studio.features import pitch_track
from voice_studio.synth import SPEAKER_A, SPEAKER_B, synthesize_utterance

SAMPLE_RATE = 16000


def mean_f0(samples: np.ndarray) -> float:
    """Mean voiced F0, tracked on 50 ms frames (readable below 100 Hz)."""
    frames = frame_signal(samples, SAMPLE_RATE, frame_ms=50.0, hop_ms=10.0)
    f0s = pitch_track(frames, SAMPLE_RATE)
    voiced = f0s[f0s > 0]
    return float(np.mean(voiced)) if len(voiced) else 0.0


def sine(frequency: float, duration_s: float = 3.0) -> np.ndarray:
    t = np.arange(int(duration_s * SAMPLE_RATE)) / SAMPLE_RATE
    return (0.8 * np.sin(2 * np.pi * frequency * t)).astype(np.float32)


@pytest.fixture(scope="module")
def model_b() -> VoiceModel:
    profile = analyze_reference("examples/samples/speaker-b-1.wav", name="speaker-b").profile
    return VoiceModel.from_profile(profile)


@pytest.fixture(scope="module")
def model_a() -> VoiceModel:
    profile = analyze_reference("examples/samples/speaker-a-1.wav", name="speaker-a").profile
    return VoiceModel.from_profile(profile)


def test_build_voice_model_from_profile(model_b: VoiceModel) -> None:
    assert model_b.name == "speaker-b"
    # Speaker B is synthesised at 205 Hz with per-syllable wander.
    assert 170.0 < model_b.mean_f0 < 210.0
    assert model_b.centroid_mean > 1000.0
    assert model_b.mfcc_mean.shape == (12,)


def test_voice_model_round_trip(tmp_path, model_b: VoiceModel) -> None:
    path = tmp_path / "model.json"
    model_b.save(str(path))
    restored = VoiceModel.load(str(path))
    assert restored.name == model_b.name
    assert restored.mean_f0 == model_b.mean_f0
    assert restored.centroid_mean == model_b.centroid_mean
    assert np.allclose(restored.mfcc_mean, model_b.mfcc_mean)
    assert np.allclose(restored.embedding.vector, model_b.embedding.vector)


def test_voice_model_rejects_bad_mfcc(model_b: VoiceModel) -> None:
    with pytest.raises(ValueError):
        VoiceModel(
            name="bad",
            mean_f0=150.0,
            f0_std=10.0,
            centroid_mean=2000.0,
            centroid_std=500.0,
            voiced_fraction=0.7,
            mfcc_mean=np.zeros(5),
            embedding=model_b.embedding,
        )


def test_pitch_shift_sine_up() -> None:
    shifted = pitch_shift(sine(120.0), SAMPLE_RATE, 1.5)
    assert len(shifted) == 3 * SAMPLE_RATE
    assert mean_f0(shifted) == pytest.approx(180.0, rel=0.15)


def test_pitch_shift_sine_down() -> None:
    shifted = pitch_shift(sine(120.0), SAMPLE_RATE, 0.7)
    assert len(shifted) == 3 * SAMPLE_RATE
    assert mean_f0(shifted) == pytest.approx(84.0, rel=0.15)


def test_pitch_shift_identity() -> None:
    original = sine(120.0)
    assert np.allclose(pitch_shift(original, SAMPLE_RATE, 1.0), original)


def test_pitch_shift_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        pitch_shift(sine(120.0), SAMPLE_RATE, 0.0)
    with pytest.raises(ValueError):
        pitch_shift(np.empty(0, dtype=np.float32), SAMPLE_RATE, 1.5)


def test_clamp_pitch_ratio() -> None:
    assert clamp_pitch_ratio(0.1) == 0.5
    assert clamp_pitch_ratio(5.0) == 2.0
    assert clamp_pitch_ratio(1.2) == 1.2


def test_spectral_tilt_moves_centroid() -> None:
    utterance = synthesize_utterance(SPEAKER_A, duration_s=3.0, seed=1)
    _, original = measure_voice(utterance, SAMPLE_RATE)
    brighter = spectral_tilt(utterance, SAMPLE_RATE, 3000.0)
    _, bright_centroid = measure_voice(brighter, SAMPLE_RATE)
    assert bright_centroid > original + 100.0
    darker = spectral_tilt(utterance, SAMPLE_RATE, 1200.0)
    _, dark_centroid = measure_voice(darker, SAMPLE_RATE)
    assert dark_centroid < original - 50.0


def test_downward_clone_reaches_brightness_target(model_a: VoiceModel) -> None:
    """A B->A clone (pitch ratio ~0.5) must land near the target centroid.

    The old ±2.5 tilt grid could not brighten a halved spectrum
    enough and left the clone 16% below the target brightness.
    """
    utterance = synthesize_utterance(SPEAKER_B, duration_s=3.0, seed=7)
    result = clone_voice(utterance, SAMPLE_RATE, model_a)
    assert result.pitch_ratio < 0.6
    assert abs(result.achieved_centroid - result.target_centroid) / result.target_centroid < 0.10


def test_clone_voice_moves_f0_toward_target(model_b: VoiceModel) -> None:
    utterance = synthesize_utterance(SPEAKER_A, duration_s=3.0, seed=1)
    source_f0, _ = measure_voice(utterance, SAMPLE_RATE)
    result = clone_voice(utterance, SAMPLE_RATE, model_b)
    cloned_f0, _ = measure_voice(result.samples, SAMPLE_RATE)
    assert abs(cloned_f0 - model_b.mean_f0) < abs(source_f0 - model_b.mean_f0)
    assert cloned_f0 == pytest.approx(model_b.mean_f0, rel=0.15)
    assert result.pitch_ratio == pytest.approx(model_b.mean_f0 / source_f0, rel=0.05)
    assert len(result.samples) == len(utterance)


def test_clone_voice_improves_similarity(model_b: VoiceModel) -> None:
    utterance = synthesize_utterance(SPEAKER_A, duration_s=3.0, seed=1)
    before = cosine_similarity(embed_samples(utterance, SAMPLE_RATE), model_b.embedding)
    result = clone_voice(utterance, SAMPLE_RATE, model_b)
    after = cosine_similarity(embed_samples(result.samples, SAMPLE_RATE), model_b.embedding)
    assert after > before
    assert after > 0.8


def test_clone_voice_handles_silence(model_b: VoiceModel) -> None:
    silence = np.zeros(3 * SAMPLE_RATE, dtype=np.float32)
    result = clone_voice(silence, SAMPLE_RATE, model_b)
    assert result.pitch_ratio == 1.0
    assert np.all(result.samples == 0.0)


def test_clone_voice_rejects_empty(model_b: VoiceModel) -> None:
    with pytest.raises(ValueError):
        clone_voice(np.empty(0, dtype=np.float32), SAMPLE_RATE, model_b)


def test_clone_utterance_adapts_spec(model_b: VoiceModel) -> None:
    samples, adapted = clone_utterance(SPEAKER_A, model_b, duration_s=3.0, seed=1)
    assert adapted.base_f0 == model_b.mean_f0
    assert "speaker-b" in adapted.name
    assert mean_f0(samples) == pytest.approx(model_b.mean_f0, rel=0.2)
    similarity = cosine_similarity(embed_samples(samples, SAMPLE_RATE), model_b.embedding)
    assert similarity > 0.85


def test_embed_samples_separates_speakers() -> None:
    utterance_a = synthesize_utterance(SPEAKER_A, duration_s=3.0, seed=1)
    utterance_b = synthesize_utterance(SPEAKER_B, duration_s=3.0, seed=1)
    embedding_a = embed_samples(utterance_a, SAMPLE_RATE)
    embedding_b = embed_samples(utterance_b, SAMPLE_RATE)
    assert cosine_similarity(embedding_a, embedding_a) == pytest.approx(1.0)
    assert cosine_similarity(embedding_a, embedding_b) < 0.8
