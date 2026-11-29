"""Frame-level acoustic features: mel spectra, MFCCs, pitch, spectral shape.

Implemented from first principles on top of numpy — no audio
dependencies beyond the standard library, so the studio stays
installable with a single ``pip install``.
"""

from __future__ import annotations

import numpy as np


def hz_to_mel(hz: float) -> float:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def mel_filterbank(
    n_mels: int = 40,
    n_fft: int = 512,
    sample_rate: int = 16000,
    fmin: float = 0.0,
    fmax: float | None = None,
) -> np.ndarray:
    """Triangular mel filterbank, shape ``(n_mels, n_fft // 2 + 1)``."""
    fmax = fmax if fmax is not None else sample_rate / 2.0
    mel_points = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    # FFT bin frequencies.
    fft_freqs = np.linspace(0, sample_rate / 2.0, n_fft // 2 + 1)
    # Bin index of each mel point, in FFT-bin units.
    bin_points = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)
    filters = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for m in range(1, n_mels + 1):
        left, center, right = bin_points[m - 1], bin_points[m], bin_points[m + 1]
        if center > left:
            filters[m - 1, left:center] = (fft_freqs[left:center] - hz_points[m - 1]) / (
                hz_points[m] - hz_points[m - 1]
            )
        if right > center:
            filters[m - 1, center:right] = (hz_points[m + 1] - fft_freqs[center:right]) / (
                hz_points[m + 1] - hz_points[m]
            )
    # Bin indices are floored, so a slope's first bin can sit just below
    # its mel point and go slightly negative — clamp to a true triangle.
    np.maximum(filters, 0.0, out=filters)
    # Slaney-style area normalisation: each filter sums to ~1 in mel space.
    enorm = 2.0 / (hz_points[2 : n_mels + 2] - hz_points[:n_mels])
    filters *= enorm[:, np.newaxis]
    return filters


def power_spectrum(frames: np.ndarray, n_fft: int = 512) -> np.ndarray:
    """Magnitude-squared rFFT per frame, shape ``(n_frames, n_fft // 2 + 1)``."""
    spectrum = np.fft.rfft(frames, n=n_fft, axis=1)
    return (spectrum.real**2 + spectrum.imag**2) / n_fft


def log_mel_spectrogram(
    frames: np.ndarray,
    sample_rate: int = 16000,
    n_mels: int = 40,
    n_fft: int = 512,
) -> np.ndarray:
    """Log-mel energies per frame, shape ``(n_frames, n_mels)``."""
    filters = mel_filterbank(n_mels=n_mels, n_fft=n_fft, sample_rate=sample_rate)
    power = power_spectrum(frames, n_fft=n_fft)
    mel_energy = power @ filters.T
    return np.log10(np.maximum(mel_energy, 1e-10))


def dct_matrix(n_input: int, n_output: int) -> np.ndarray:
    """Orthonormal DCT-II matrix, shape ``(n_output, n_input)``."""
    n = np.arange(n_input, dtype=np.float64)
    k = np.arange(n_output, dtype=np.float64)[:, None]
    matrix = np.cos(np.pi / n_input * (n + 0.5) * k)
    matrix *= np.sqrt(2.0 / n_input)
    matrix[0] *= np.sqrt(0.5)
    return matrix


def mfcc(
    frames: np.ndarray,
    sample_rate: int = 16000,
    n_mfcc: int = 13,
    n_mels: int = 40,
    n_fft: int = 512,
) -> np.ndarray:
    """MFCCs per frame (first coefficient dropped: it tracks loudness).

    Returns shape ``(n_frames, n_mfcc)`` where column 0 is cepstral
    coefficient 1 (energy is deliberately excluded so the embedding
    describes timbre, not volume).
    """
    log_mel = log_mel_spectrogram(frames, sample_rate, n_mels=n_mels, n_fft=n_fft)
    dct = dct_matrix(n_mels, n_mfcc + 1)
    cepstra = log_mel @ dct.T
    return cepstra[:, 1:]


def spectral_envelope(magnitudes: np.ndarray, lifter_cutoff: int = 30) -> np.ndarray:
    """Smooth spectral envelope of each magnitude frame (cepstral liftering).

    Takes log-magnitude spectra, keeps only the low-quefrency part of
    the real cepstrum (the broad spectral shape — the formants) and
    drops the high-quefrency detail (the individual harmonics), then
    exponentiates back to a magnitude envelope. Input shape
    ``(n_frames, n_bins)`` or ``(n_bins,)``; output matches the input
    shape. The envelope of a flat spectrum is flat, and of a harmonic
    stack it peaks near the formants instead of at every harmonic.
    """
    magnitudes = np.asarray(magnitudes, dtype=np.float64)
    single = magnitudes.ndim == 1
    if single:
        magnitudes = magnitudes[None, :]
    n_bins = magnitudes.shape[1]
    n_fft = 2 * (n_bins - 1)
    log_mag = np.log(np.maximum(magnitudes, 1e-10))
    cepstrum = np.fft.irfft(log_mag, n=n_fft, axis=1)
    cutoff = int(min(max(lifter_cutoff, 1), n_fft // 2))
    lifter = np.zeros(n_fft, dtype=np.float64)
    lifter[: cutoff + 1] = 1.0
    # Raised-cosine taper over the next half-cutoff quefrencies so the
    # lifter never cuts the cepstrum off abruptly (that would ring).
    taper_len = max(1, cutoff // 2)
    taper = 0.5 * (1.0 + np.cos(np.pi * np.arange(taper_len) / taper_len))
    end = min(cutoff + 1 + taper_len, n_fft)
    lifter[cutoff + 1 : end] = taper[: end - cutoff - 1]
    smoothed = np.fft.rfft(cepstrum * lifter, n=n_fft, axis=1)
    envelope = np.exp(smoothed.real)
    return envelope[0] if single else envelope


def spectral_centroid(frames: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    """Brightness per frame: magnitude-weighted mean frequency in Hz."""
    n_fft = 512
    magnitudes = np.sqrt(power_spectrum(frames, n_fft=n_fft))
    freqs = np.linspace(0, sample_rate / 2.0, n_fft // 2 + 1)
    total = magnitudes.sum(axis=1)
    centroid = (magnitudes @ freqs) / np.maximum(total, 1e-12)
    return np.where(total > 0, centroid, 0.0)


def estimate_f0(
    frame: np.ndarray,
    sample_rate: int = 16000,
    fmin: float = 50.0,
    fmax: float = 400.0,
) -> float:
    """Fundamental frequency of one frame via autocorrelation.

    Returns 0.0 when the frame looks unvoiced (weak periodicity).
    """
    frame = frame - np.mean(frame)
    if np.max(np.abs(frame)) < 1e-4:
        return 0.0
    autocorr = np.correlate(frame, frame, mode="full")[len(frame) - 1 :]
    autocorr /= autocorr[0]
    min_lag = max(1, int(sample_rate / fmax))
    max_lag = min(len(autocorr) - 1, int(sample_rate / fmin))
    if max_lag <= min_lag:
        return 0.0
    segment = autocorr[min_lag : max_lag + 1]
    peak = int(np.argmax(segment)) + min_lag
    if autocorr[peak] < 0.3:
        return 0.0
    # Parabolic interpolation around the peak for sub-sample accuracy.
    if 0 < peak < len(autocorr) - 1:
        a, b, c = autocorr[peak - 1], autocorr[peak], autocorr[peak + 1]
        denom = a - 2 * b + c
        shift = 0.5 * (a - c) / denom if denom != 0 else 0.0
    else:
        shift = 0.0
    lag = peak + shift
    return float(sample_rate / lag) if lag > 0 else 0.0


def pitch_track(frames: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    """F0 per frame (0.0 for unvoiced frames)."""
    return np.array([estimate_f0(frame, sample_rate) for frame in frames], dtype=np.float64)
