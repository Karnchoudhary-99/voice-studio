"""Unit tests for reference analysis: profiles, persistence, CLI errors."""

import json

import numpy as np
import pytest

from voice_studio.analyze import analyze_reference, describe
from voice_studio.audio import write_wav
from voice_studio.embedding import cosine_similarity
from voice_studio.synth import SPEAKER_A, SPEAKER_B, synthesize_utterance

SR = 16000


def _sample_wav(tmp_path, spec, seed, name):
    path = tmp_path / name
    samples = synthesize_utterance(spec, duration_s=3.0, seed=seed, sample_rate=SR)
    write_wav(str(path), samples, SR)
    return str(path)


def test_analyze_reference_returns_profile(tmp_path):
    path = _sample_wav(tmp_path, SPEAKER_A, seed=1, name="a1.wav")
    result = analyze_reference(path, name="alice")
    profile = result.profile
    assert profile.name == "alice"
    assert profile.sample_rate == SR
    assert profile.duration_s == pytest.approx(3.0, abs=0.3)
    assert profile.mean_f0 == pytest.approx(SPEAKER_A.base_f0, rel=0.25)
    assert profile.voiced_fraction > 0.5
    assert result.n_frames > 100


def test_analyze_same_speaker_similar(tmp_path):
    a1 = analyze_reference(_sample_wav(tmp_path, SPEAKER_A, 1, "a1.wav")).profile
    a2 = analyze_reference(_sample_wav(tmp_path, SPEAKER_A, 2, "a2.wav")).profile
    b1 = analyze_reference(_sample_wav(tmp_path, SPEAKER_B, 1, "b1.wav")).profile
    assert cosine_similarity(a1.embedding, a2.embedding) > cosine_similarity(
        a1.embedding, b1.embedding
    )


def test_analyze_resamples_other_sample_rates(tmp_path):
    path = tmp_path / "a-8k.wav"
    samples = synthesize_utterance(SPEAKER_A, duration_s=3.0, seed=1, sample_rate=8000)
    write_wav(str(path), samples, 8000)
    result = analyze_reference(str(path))
    assert result.profile.sample_rate == SR
    assert result.profile.mean_f0 == pytest.approx(SPEAKER_A.base_f0, rel=0.3)


def test_analyze_rejects_silence(tmp_path):
    path = tmp_path / "silence.wav"
    write_wav(str(path), np.zeros(SR * 3, dtype=np.float32), SR)
    with pytest.raises(ValueError, match="usable speech"):
        analyze_reference(str(path))


def test_analyze_rejects_too_short_clip(tmp_path):
    path = tmp_path / "short.wav"
    samples = synthesize_utterance(SPEAKER_A, duration_s=0.5, seed=1, sample_rate=SR)
    write_wav(str(path), samples, SR)
    with pytest.raises(ValueError, match="usable speech"):
        analyze_reference(str(path))


def test_analyze_rejects_missing_file():
    with pytest.raises(ValueError, match="cannot read"):
        analyze_reference("/nonexistent/nope.wav")


def test_profile_json_round_trip(tmp_path):
    path = _sample_wav(tmp_path, SPEAKER_A, seed=1, name="a1.wav")
    profile = analyze_reference(path, name="alice").profile
    json_path = tmp_path / "alice.json"
    profile.save(str(json_path))
    data = json.loads(json_path.read_text())
    assert data["name"] == "alice"
    assert len(data["embedding"]["vector"]) == 30
    from voice_studio.analyze import SpeakerProfile

    restored = SpeakerProfile.load(str(json_path))
    assert restored.name == profile.name
    assert cosine_similarity(restored.embedding, profile.embedding) == pytest.approx(1.0)


def test_describe_mentions_name_pitch_and_duration(tmp_path):
    path = _sample_wav(tmp_path, SPEAKER_B, seed=1, name="b1.wav")
    profile = analyze_reference(path, name="bob").profile
    summary = describe(profile)
    assert "bob" in summary
    assert "Hz" in summary
    assert "3.0s" in summary


def test_write_wav_round_trip(tmp_path):
    path = tmp_path / "roundtrip.wav"
    samples = np.linspace(-0.5, 0.5, 1600, dtype=np.float32)
    write_wav(str(path), samples, SR)
    from voice_studio.audio import load_wav

    loaded, sr = load_wav(str(path))
    assert sr == SR
    np.testing.assert_allclose(loaded, samples, atol=1e-3)
