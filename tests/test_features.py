"""Unit tests for mel spectra, MFCCs, pitch estimation, and spectral centroid."""

import numpy as np
import pytest

from voice_studio.audio import frame_signal
from voice_studio.features import (
    dct_matrix,
    estimate_f0,
    log_mel_spectrogram,
    mel_filterbank,
    mfcc,
    pitch_track,
    power_spectrum,
    spectral_centroid,
    spectral_envelope,
)

SR = 16000


def _tone(freq: float, duration: float = 0.5, amplitude: float = 0.5) -> np.ndarray:
    t = np.arange(int(SR * duration), dtype=np.float64) / SR
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_mel_filterbank_shape_and_rows():
    filters = mel_filterbank(n_mels=40, n_fft=512, sample_rate=SR)
    assert filters.shape == (40, 257)
    assert np.all(filters >= 0)
    # Every filter peaks somewhere and each interior frequency bin is covered
    # (the DC and Nyquist edge bins legitimately get zero weight).
    assert np.all(filters.max(axis=1) > 0)
    assert np.all(filters.sum(axis=0)[1:-1] > 0)


def test_power_spectrum_peak_at_tone_frequency():
    frames = frame_signal(_tone(1000.0), SR)
    power = power_spectrum(frames, n_fft=512)
    assert power.shape[1] == 257
    # 1000 Hz at 16 kHz with 512-point FFT is bin 32.
    peak_bins = np.argmax(power, axis=1)
    assert np.all(np.abs(peak_bins - 32) <= 1)


def test_log_mel_spectrogram_shape_and_finite():
    frames = frame_signal(_tone(440.0), SR)
    log_mel = log_mel_spectrogram(frames, SR)
    assert log_mel.shape == (frames.shape[0], 40)
    assert np.all(np.isfinite(log_mel))


def test_mfcc_shape_and_first_coeff_dropped():
    frames = frame_signal(_tone(440.0), SR)
    coeffs = mfcc(frames, SR)
    assert coeffs.shape == (frames.shape[0], 13)
    assert np.all(np.isfinite(coeffs))
    # MFCCs of a steady tone are near-constant across frames.
    assert np.all(coeffs.std(axis=0) < 1.0)


def test_dct_matrix_orthonormal():
    matrix = dct_matrix(40, 13)
    product = matrix @ matrix.T
    np.testing.assert_allclose(product, np.eye(13), atol=1e-10)


def test_estimate_f0_pure_tones():
    for freq in (100.0, 120.0, 200.0, 300.0):
        frame = _tone(freq, duration=0.1)
        estimated = estimate_f0(frame, SR)
        assert estimated == pytest.approx(freq, rel=0.03), freq


def test_estimate_f0_silence_and_noise_are_unvoiced():
    assert estimate_f0(np.zeros(400, dtype=np.float32), SR) == 0.0
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.5, 400).astype(np.float32)
    assert estimate_f0(noise, SR) == 0.0


def test_pitch_track_marks_silence_frames_unvoiced():
    tone = _tone(150.0, duration=0.3)
    padded = np.concatenate([np.zeros(8000, dtype=np.float32), tone])
    frames = frame_signal(padded, SR)
    f0s = pitch_track(frames, SR)
    assert len(f0s) == len(frames)
    voiced = f0s[f0s > 0]
    assert len(voiced) > 0
    assert np.median(voiced) == pytest.approx(150.0, rel=0.05)
    # Leading silence frames are unvoiced.
    assert np.all(f0s[:20] == 0.0)


def test_spectral_centroid_brighter_for_high_tone():
    low = spectral_centroid(frame_signal(_tone(300.0), SR), SR)
    high = spectral_centroid(frame_signal(_tone(3000.0), SR), SR)
    assert np.mean(low) < np.mean(high)
    assert np.mean(low) == pytest.approx(300.0, rel=0.25)
    assert np.mean(high) == pytest.approx(3000.0, rel=0.25)


def test_spectral_envelope_flat_for_flat_spectrum():
    flat = np.ones((4, 257))
    envelope = spectral_envelope(flat)
    assert envelope.shape == (4, 257)
    # A flat spectrum has no formants: the envelope stays flat.
    assert np.allclose(envelope, envelope[:, :1], rtol=0.05)


def test_spectral_envelope_peaks_at_tone_frequency():
    frames = frame_signal(_tone(1000.0), SR)
    magnitudes = np.sqrt(power_spectrum(frames, n_fft=512))
    envelope = spectral_envelope(magnitudes)
    freqs = np.linspace(0, SR / 2.0, 257)
    peak_freq = freqs[int(np.argmax(np.mean(envelope, axis=0)))]
    assert peak_freq == pytest.approx(1000.0, abs=100.0)


def test_spectral_envelope_is_smoother_than_spectrum():
    # A harmonic stack has a spiky spectrum; its envelope keeps the
    # broad shape (formants) and drops the harmonic ripple.
    from voice_studio.synth import SPEAKER_A, synthesize_utterance

    samples = synthesize_utterance(SPEAKER_A, duration_s=1.0, seed=0, sample_rate=SR)
    frames = frame_signal(samples, SR)
    magnitudes = np.sqrt(power_spectrum(frames, n_fft=512))
    envelope = spectral_envelope(magnitudes)
    log_mag = np.log(np.maximum(magnitudes, 1e-10))
    log_env = np.log(np.maximum(envelope, 1e-10))
    ripple_mag = np.mean(np.abs(np.diff(log_mag, axis=1)))
    ripple_env = np.mean(np.abs(np.diff(log_env, axis=1)))
    assert ripple_env < 0.5 * ripple_mag
    # ...while still tracking the spectrum's overall level.
    assert np.corrcoef(log_mag.ravel(), log_env.ravel())[0, 1] > 0.5


def test_spectral_envelope_single_frame_shape():
    envelope = spectral_envelope(np.ones(257))
    assert envelope.shape == (257,)
    assert np.all(np.isfinite(envelope))
