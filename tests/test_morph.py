"""Tests for voice morphing: slerp, profile blends, model blends."""

from __future__ import annotations

import math

import numpy as np
import pytest

from voice_studio.analyze import analyze_reference
from voice_studio.audio import TARGET_SAMPLE_RATE, write_wav
from voice_studio.clone import VoiceModel
from voice_studio.embedding import SpeakerEmbedding
from voice_studio.morph import morph_embeddings, morph_models, morph_profiles, slerp
from voice_studio.synth import SPEAKER_A, SPEAKER_B, synthesize_utterance


def _unit_vector(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vector = rng.normal(size=30)
    return vector / np.linalg.norm(vector)


def _embedding(seed: int, mean_f0: float = 150.0) -> SpeakerEmbedding:
    return SpeakerEmbedding(
        vector=_unit_vector(seed),
        mean_f0=mean_f0,
        f0_std=10.0,
        voiced_fraction=0.7,
    )


def _profile_for(spec, name: str, seed: int = 0):
    samples = synthesize_utterance(spec, duration_s=3.0, seed=seed, sample_rate=TARGET_SAMPLE_RATE)
    path = f"/tmp/voice-studio-test-morph-{name}.wav"
    write_wav(path, samples, TARGET_SAMPLE_RATE)
    return analyze_reference(path, name=name).profile


# --- Slerp -----------------------------------------------------------------


def test_slerp_endpoints() -> None:
    a, b = _unit_vector(1), _unit_vector(2)
    assert np.allclose(slerp(a, b, 0.0), a)
    assert np.allclose(slerp(a, b, 1.0), b)


def test_slerp_stays_on_the_sphere() -> None:
    a, b = _unit_vector(1), _unit_vector(2)
    for weight in (0.1, 0.25, 0.5, 0.75, 0.9):
        assert np.linalg.norm(slerp(a, b, weight)) == pytest.approx(1.0)


def test_slerp_halfway_is_symmetric() -> None:
    a, b = _unit_vector(1), _unit_vector(2)
    mid = slerp(a, b, 0.5)
    assert float(np.dot(mid, a)) == pytest.approx(float(np.dot(mid, b)))


def test_slerp_parallel_falls_back() -> None:
    a = _unit_vector(1)
    assert np.allclose(slerp(a, a, 0.5), a)
    assert np.linalg.norm(slerp(a, a, 0.5)) == pytest.approx(1.0)


def test_slerp_rejects_bad_weight() -> None:
    a, b = _unit_vector(1), _unit_vector(2)
    with pytest.raises(ValueError):
        slerp(a, b, 1.5)
    with pytest.raises(ValueError):
        slerp(a, b, -0.1)


# --- Embedding morphs ------------------------------------------------------


def test_morph_embeddings_pitch_is_geometric() -> None:
    a = _embedding(1, mean_f0=120.0)
    b = _embedding(2, mean_f0=240.0)
    morphed = morph_embeddings(a, b, 0.5)
    assert morphed.mean_f0 == pytest.approx(math.sqrt(120.0 * 240.0))
    assert morphed.f0_std == pytest.approx(10.0)
    assert morphed.voiced_fraction == pytest.approx(0.7)


def test_morph_embeddings_endpoints() -> None:
    a = _embedding(1, mean_f0=120.0)
    b = _embedding(2, mean_f0=240.0)
    assert np.allclose(morph_embeddings(a, b, 0.0).vector, a.vector)
    assert np.allclose(morph_embeddings(a, b, 1.0).vector, b.vector)


# --- Profile morphs --------------------------------------------------------


def test_morph_profiles_is_symmetric_at_half() -> None:
    a = _profile_for(SPEAKER_A, "alice")
    b = _profile_for(SPEAKER_B, "bob")
    result = morph_profiles(a, b, 0.5)
    assert result.similarity_to_first == pytest.approx(result.similarity_to_second, abs=0.01)
    assert 0.85 < result.similarity_to_first < 0.95
    assert result.profile.mean_f0 == pytest.approx(math.sqrt(a.mean_f0 * b.mean_f0), rel=0.02)


def test_morph_profiles_endpoints_are_the_parents() -> None:
    a = _profile_for(SPEAKER_A, "alice")
    b = _profile_for(SPEAKER_B, "bob")
    assert morph_profiles(a, b, 0.0).similarity_to_first == pytest.approx(1.0)
    assert morph_profiles(a, b, 1.0).similarity_to_second == pytest.approx(1.0)


def test_morph_similarity_moves_monotonically() -> None:
    a = _profile_for(SPEAKER_A, "alice")
    b = _profile_for(SPEAKER_B, "bob")
    sims_to_b = [morph_profiles(a, b, w).similarity_to_second for w in (0.0, 0.25, 0.5, 0.75, 1.0)]
    assert sims_to_b == sorted(sims_to_b)


def test_morph_profile_tracks_parents() -> None:
    a = _profile_for(SPEAKER_A, "alice")
    b = _profile_for(SPEAKER_B, "bob")
    result = morph_profiles(a, b, 0.5, name="blend")
    assert result.profile.name == "blend"
    assert "alice" in result.profile.source_path
    assert "bob" in result.profile.source_path
    assert result.profile.n_references == a.n_references + b.n_references
    assert "blend" in result.describe()


def test_morph_rejects_bad_weight() -> None:
    a = _profile_for(SPEAKER_A, "alice")
    b = _profile_for(SPEAKER_B, "bob")
    with pytest.raises(ValueError):
        morph_profiles(a, b, 1.2)


def test_morph_models_blends_pitch() -> None:
    model_a = VoiceModel.from_profile(_profile_for(SPEAKER_A, "alice"))
    model_b = VoiceModel.from_profile(_profile_for(SPEAKER_B, "bob"))
    morphed = morph_models(model_a, model_b, 0.5)
    assert morphed.mean_f0 == pytest.approx(math.sqrt(model_a.mean_f0 * model_b.mean_f0), rel=0.02)
    assert morphed.name == "alice-bob-blend"
