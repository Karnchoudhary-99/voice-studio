"""Unit tests for WAV loading, resampling, framing, and silence trimming."""

import wave

import numpy as np
import pytest

from voice_studio.audio import (
    AudioError,
    condition_reference,
    frame_energy,
    frame_signal,
    load_wav,
    load_wav_bytes,
    peak_normalize,
    resample,
    rms_normalize,
    spectral_gate_denoise,
    trim_silence,
    write_wav_bytes,
)


def _write_wav(path, samples, sample_rate=16000, sample_width=2, n_channels=1):
    if sample_width == 1:
        data = ((samples * 127.0) + 128.0).clip(0, 255).astype(np.uint8).tobytes()
    elif sample_width == 2:
        data = (samples * 32767.0).astype("<i2").tobytes()
    elif sample_width == 4:
        data = (samples * 2147483647.0).astype("<i4").tobytes()
    else:  # pragma: no cover - exercised via 24-bit branch below
        raise ValueError(sample_width)
    if n_channels > 1:
        data = np.frombuffer(data, dtype=np.uint8)
        data = np.tile(data.reshape(-1, 1), (1, n_channels)).tobytes()
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(n_channels)
        wav.setsampwidth(sample_width)
        wav.setframerate(sample_rate)
        wav.writeframes(data)


def test_load_wav_16bit_round_trip(tmp_path):
    path = tmp_path / "tone.wav"
    t = np.linspace(0, 0.1, 1600, endpoint=False)
    samples = 0.5 * np.sin(2 * np.pi * 440.0 * t).astype(np.float32)
    _write_wav(path, samples)
    loaded, sr = load_wav(str(path))
    assert sr == 16000
    assert len(loaded) == 1600
    np.testing.assert_allclose(loaded, samples, atol=1e-3)


def test_load_wav_8bit_and_32bit(tmp_path):
    t = np.linspace(0, 0.05, 800, endpoint=False)
    samples = 0.5 * np.sin(2 * np.pi * 220.0 * t).astype(np.float32)
    for width in (1, 4):
        path = tmp_path / f"tone{width}.wav"
        _write_wav(path, samples, sample_width=width)
        loaded, _ = load_wav(str(path))
        assert len(loaded) == 800
        assert np.max(np.abs(loaded)) == pytest.approx(0.5, abs=0.02)


def test_load_wav_24bit(tmp_path):
    path = tmp_path / "tone24.wav"
    t = np.linspace(0, 0.05, 800, endpoint=False)
    samples = 0.5 * np.sin(2 * np.pi * 220.0 * t)
    ints = (samples * 8388607.0).astype(np.int32)
    packed = np.empty((800, 3), dtype=np.uint8)
    packed[:, 0] = ints & 0xFF
    packed[:, 1] = (ints >> 8) & 0xFF
    packed[:, 2] = (ints >> 16) & 0xFF
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(3)
        wav.setframerate(16000)
        wav.writeframes(packed.tobytes())
    loaded, _ = load_wav(str(path))
    assert len(loaded) == 800
    np.testing.assert_allclose(loaded, samples, atol=1e-3)


def test_load_wav_stereo_downmix(tmp_path):
    path = tmp_path / "stereo.wav"
    left = np.full(800, 0.8, dtype=np.float32)
    right = np.full(800, 0.4, dtype=np.float32)
    interleaved = np.empty(1600, dtype=np.float32)
    interleaved[0::2] = left
    interleaved[1::2] = right
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes((interleaved * 32767.0).astype("<i2").tobytes())
    loaded, _ = load_wav(str(path))
    assert len(loaded) == 800
    np.testing.assert_allclose(loaded, 0.6, atol=1e-3)


def test_load_wav_missing_file_raises():
    with pytest.raises(AudioError, match="cannot read"):
        load_wav("/nonexistent/nope.wav")


def test_load_wav_not_a_wav(tmp_path):
    path = tmp_path / "fake.wav"
    path.write_text("this is not a wav file")
    with pytest.raises(AudioError, match="cannot read"):
        load_wav(str(path))


def test_resample_identity_and_downsample():
    samples = np.arange(16000, dtype=np.float32) / 16000.0
    assert np.array_equal(resample(samples, 16000, 16000), samples)
    down = resample(samples, 16000, 8000)
    assert len(down) == 8000
    assert down[0] == pytest.approx(0.0)
    assert down[-1] == pytest.approx(1.0, abs=1e-3)
    up = resample(samples, 8000, 16000)
    assert len(up) == 32000


def test_peak_normalize_scales_and_ignores_silence():
    samples = np.array([0.0, 0.2, -0.4, 0.1], dtype=np.float32)
    normalized = peak_normalize(samples)
    assert np.max(np.abs(normalized)) == pytest.approx(0.9)
    silence = np.zeros(10, dtype=np.float32)
    assert np.array_equal(peak_normalize(silence), silence)


def test_frame_signal_shape_and_hann_window():
    samples = np.ones(16000, dtype=np.float32)
    frames = frame_signal(samples, 16000)
    assert frames.shape == (98, 400)  # 25ms frames, 10ms hop over 1s
    # Hann window: first sample of each frame is ~0, middle is ~1.
    assert frames[0, 0] == pytest.approx(0.0, abs=1e-6)
    assert frames[0, 200] == pytest.approx(1.0, abs=1e-3)


def test_frame_signal_too_short_returns_empty():
    frames = frame_signal(np.ones(100, dtype=np.float32), 16000)
    assert frames.shape == (0, 400)


def test_frame_energy_silence_vs_tone():
    silence = np.zeros((3, 400), dtype=np.float32)
    tone = np.full((3, 400), 0.5, dtype=np.float32)
    assert np.all(frame_energy(silence) == 0.0)
    assert np.all(frame_energy(tone) == pytest.approx(0.25))


def test_trim_silence_keeps_speech():
    sr = 16000
    speech = np.full(sr, 0.5, dtype=np.float32)  # 1s of speech
    padded = np.concatenate([np.zeros(sr // 2), speech, np.zeros(sr // 2)])
    trimmed = trim_silence(padded, sr)
    # 1s speech + 100ms margin each side ~= 1.2s, well under the 2s input.
    assert 0.9 * sr <= len(trimmed) <= 1.4 * sr


def test_rms_normalize_targets_rms_and_ignores_silence():
    samples = np.full(1000, 0.2, dtype=np.float32)
    normalized = rms_normalize(samples)
    assert float(np.sqrt(np.mean(normalized.astype(np.float64) ** 2))) == pytest.approx(
        0.1, rel=1e-3
    )
    silence = np.zeros(10, dtype=np.float32)
    assert np.array_equal(rms_normalize(silence), silence)


def test_rms_normalize_caps_peak():
    samples = np.zeros(10000, dtype=np.float32)
    samples[0] = 0.01  # tiny RMS, sharp peak: naive scaling would clip
    normalized = rms_normalize(samples)
    assert np.max(np.abs(normalized)) == pytest.approx(0.95)


def _noise_plus_tone(seed=7):
    rng = np.random.default_rng(seed)
    sr = 16000
    noise = rng.normal(0, 0.05, sr // 2).astype(np.float32)
    t = np.arange(sr, dtype=np.float64) / sr
    tone = (0.5 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    tail = tone + rng.normal(0, 0.05, sr).astype(np.float32)
    return np.concatenate([noise, tail]), sr


def test_spectral_gate_denoise_reduces_noise_keeps_tone():
    samples, sr = _noise_plus_tone()
    denoised = spectral_gate_denoise(samples, sr)
    assert len(denoised) == len(samples)
    noise_before = float(np.sqrt(np.mean(samples[: sr // 2].astype(np.float64) ** 2)))
    noise_after = float(np.sqrt(np.mean(denoised[: sr // 2].astype(np.float64) ** 2)))
    assert noise_after < 0.6 * noise_before
    tone_before = float(np.sqrt(np.mean(samples[sr // 2 :].astype(np.float64) ** 2)))
    tone_after = float(np.sqrt(np.mean(denoised[sr // 2 :].astype(np.float64) ** 2)))
    assert tone_after == pytest.approx(tone_before, rel=0.1)


def test_spectral_gate_denoise_leaves_clean_tone_unchanged():
    sr = 16000
    t = np.arange(2 * sr, dtype=np.float64) / sr
    tone = (0.5 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    denoised = spectral_gate_denoise(tone, sr)
    assert np.max(np.abs(denoised - tone)) == pytest.approx(0.0, abs=1e-6)


def test_spectral_gate_denoise_silence_and_short_input():
    silence = np.zeros(16000, dtype=np.float32)
    assert np.array_equal(spectral_gate_denoise(silence, 16000), silence)
    short = np.array([0.1, -0.2, 0.3], dtype=np.float32)
    assert np.array_equal(spectral_gate_denoise(short, 16000), short)


def test_condition_reference_trims_and_levels():
    sr = 16000
    rng = np.random.default_rng(3)
    speech = (0.4 * np.sin(2 * np.pi * 220.0 * np.arange(sr, dtype=np.float64) / sr)).astype(
        np.float32
    )
    padded = np.concatenate(
        [np.zeros(sr // 2), speech, rng.normal(0, 0.01, sr // 2).astype(np.float32)]
    )
    conditioned = condition_reference(padded, sr)
    assert len(conditioned) < len(padded)
    rms = float(np.sqrt(np.mean(conditioned.astype(np.float64) ** 2)))
    assert rms == pytest.approx(0.1, rel=0.15)


def test_trim_silence_all_silence_returns_empty():
    trimmed = trim_silence(np.zeros(16000, dtype=np.float32), 16000)
    assert len(trimmed) == 0


def test_wav_bytes_round_trip():
    rng = np.random.default_rng(7)
    samples = rng.uniform(-0.8, 0.8, 16000).astype(np.float32)
    data = write_wav_bytes(samples, 16000)
    assert data[:4] == b"RIFF"
    recovered, sample_rate = load_wav_bytes(data)
    assert sample_rate == 16000
    assert len(recovered) == len(samples)
    assert np.max(np.abs(recovered - samples)) < 2 / 32768 + 1e-6  # ~1 LSB each way


def test_wav_bytes_rejects_non_wav():
    with pytest.raises(AudioError):
        load_wav_bytes(b"this is not a wav file at all")


def test_wav_bytes_rejects_empty():
    with pytest.raises(AudioError):
        load_wav_bytes(b"")
