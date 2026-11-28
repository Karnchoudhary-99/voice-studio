"""Unit tests for WAV loading, resampling, framing, and silence trimming."""

import wave

import numpy as np
import pytest

from voice_studio.audio import (
    AudioError,
    frame_energy,
    frame_signal,
    load_wav,
    peak_normalize,
    resample,
    trim_silence,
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


def test_trim_silence_all_silence_returns_empty():
    trimmed = trim_silence(np.zeros(16000, dtype=np.float32), 16000)
    assert len(trimmed) == 0
