"""Unit tests for reference analysis: profiles, persistence, CLI errors."""

import json

import numpy as np
import pytest

from voice_studio.analyze import (
    analyze_reference,
    analyze_references,
    analyze_samples,
    describe,
)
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


def _noisy_wav(tmp_path, seed, name, noise_level=0.08):
    rng = np.random.default_rng(100 + seed)
    samples = synthesize_utterance(SPEAKER_A, duration_s=3.0, seed=seed, sample_rate=SR)
    noisy = np.clip(samples + rng.normal(0, noise_level, len(samples)).astype(np.float32), -1, 1)
    path = tmp_path / name
    write_wav(str(path), noisy, SR)
    return str(path)


def test_analyze_references_averages_noisy_clips(tmp_path):
    clean = analyze_reference(_sample_wav(tmp_path, SPEAKER_A, seed=0, name="clean.wav")).profile
    noisy_paths = [_noisy_wav(tmp_path, seed=k, name=f"noisy{k}.wav") for k in range(3)]
    singles = [
        cosine_similarity(clean.embedding, analyze_reference(path).profile.embedding)
        for path in noisy_paths
    ]
    result = analyze_references(noisy_paths, name="alice-noisy")
    profile = result.profile
    assert profile.n_references == 3
    assert profile.duration_s == pytest.approx(9.0, abs=0.6)
    assert result.n_frames > 3 * 100
    multi = cosine_similarity(clean.embedding, profile.embedding)
    assert multi > float(np.mean(singles))
    assert multi > 0.9
    assert "3 reference clips" in describe(profile)


def test_analyze_reference_denoise_improves_noisy_clip(tmp_path):
    clean = analyze_reference(_sample_wav(tmp_path, SPEAKER_A, seed=0, name="clean.wav")).profile
    noisy = _noisy_wav(tmp_path, seed=1, name="noisy.wav")
    plain = cosine_similarity(clean.embedding, analyze_reference(noisy).profile.embedding)
    denoised = cosine_similarity(
        clean.embedding, analyze_reference(noisy, denoise=True).profile.embedding
    )
    assert denoised > plain + 0.03


def test_analyze_references_save_load_round_trip(tmp_path):
    paths = [_sample_wav(tmp_path, SPEAKER_A, seed=k, name=f"a{k}.wav") for k in range(2)]
    profile = analyze_references(paths, name="alice").profile
    saved = tmp_path / "alice.json"
    profile.save(str(saved))
    from voice_studio.analyze import SpeakerProfile

    restored = SpeakerProfile.load(str(saved))
    assert restored.n_references == 2
    assert restored.name == "alice"
    assert cosine_similarity(restored.embedding, profile.embedding) == pytest.approx(1.0)


def test_speaker_profile_loads_legacy_json_without_n_references(tmp_path):
    profile = analyze_reference(_sample_wav(tmp_path, SPEAKER_A, seed=1, name="a1.wav")).profile
    data = profile.to_dict()
    del data["n_references"]
    legacy = tmp_path / "legacy.json"
    legacy.write_text(json.dumps(data))
    from voice_studio.analyze import SpeakerProfile

    restored = SpeakerProfile.load(str(legacy))
    assert restored.n_references == 1


def test_analyze_references_rejects_short_clip(tmp_path):
    good = _sample_wav(tmp_path, SPEAKER_A, seed=1, name="good.wav")
    short = tmp_path / "short.wav"
    write_wav(
        str(short),
        synthesize_utterance(SPEAKER_A, duration_s=0.3, seed=2, sample_rate=SR),
        SR,
    )
    with pytest.raises(ValueError, match="usable speech"):
        analyze_references([good, str(short)])


def test_analyze_references_rejects_empty_list():
    with pytest.raises(ValueError, match="at least one"):
        analyze_references([])


def test_analyze_samples_matches_file_analysis(tmp_path):
    path = _sample_wav(tmp_path, SPEAKER_A, seed=1, name="a1.wav")
    from voice_studio.audio import load_wav

    samples, sample_rate = load_wav(path)
    by_file = analyze_reference(path, name="alice").profile
    by_samples = analyze_samples(samples, sample_rate, name="alice").profile
    assert cosine_similarity(by_file.embedding, by_samples.embedding) == pytest.approx(
        1.0, abs=1e-6
    )
    assert by_samples.mean_f0 == pytest.approx(by_file.mean_f0)
    assert by_samples.source_path == "in-memory"


def test_analyze_samples_rejects_silence():
    samples = np.zeros(SR * 3, dtype=np.float32)
    with pytest.raises(ValueError, match="usable speech"):
        analyze_samples(samples, SR)


def test_analyze_result_carries_quality(tmp_path):
    path = _sample_wav(tmp_path, SPEAKER_A, seed=1, name="a1.wav")
    result = analyze_reference(path, name="alice")
    assert result.quality is not None
    assert result.quality.verdict == "excellent"
    assert result.qualities == (result.quality,)


def test_analyze_result_flags_noisy_reference(tmp_path):
    rng = np.random.default_rng(0)
    clean = synthesize_utterance(SPEAKER_A, duration_s=3.0, seed=1, sample_rate=SR)
    noisy = clean + rng.normal(0, 0.05, len(clean)).astype(np.float32)
    path = tmp_path / "noisy.wav"
    write_wav(str(path), noisy, SR)
    result = analyze_reference(str(path), name="alice")
    assert result.quality is not None
    assert result.quality.verdict in ("usable", "good")
    assert any("noise" in issue for issue in result.quality.issues)


def test_analyze_references_reports_worst_clip_quality(tmp_path):
    good = _sample_wav(tmp_path, SPEAKER_A, seed=1, name="good.wav")
    rng = np.random.default_rng(0)
    clean = synthesize_utterance(SPEAKER_A, duration_s=3.0, seed=2, sample_rate=SR)
    noisy = clean + rng.normal(0, 0.05, len(clean)).astype(np.float32)
    bad = tmp_path / "bad.wav"
    write_wav(str(bad), noisy, SR)
    result = analyze_references([good, str(bad)], name="alice")
    assert len(result.qualities) == 2
    assert result.qualities[0].verdict == "excellent"
    assert result.quality.verdict == result.qualities[1].verdict
    assert result.quality.verdict != "excellent"
