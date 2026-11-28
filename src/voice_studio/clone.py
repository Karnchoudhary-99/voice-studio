"""Few-shot voice cloning: adapt a base voice to a reference speaker.

A ``VoiceModel`` is the clonable form of a speaker: it carries the
target pitch, brightness and timbre statistics decoded from a
``SpeakerProfile``'s embedding. ``clone_voice`` then reshapes any
base recording toward that model — pitch-shifted to the target F0,
spectrally tilted toward the target brightness — and
``clone_utterance`` adapts a synthetic speaker's parameters instead,
which is the path the text-to-speech stage will drive.

Everything is signal processing on top of numpy: no trained neural
model, so a clone is a transparent, reproducible transform rather
than a black box, and the honest limits in the README apply.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from voice_studio.analyze import SpeakerProfile
from voice_studio.embedding import SpeakerEmbedding

# The embedding vector layout is defined in embedding.py: entries
# 0..11 are the MFCC means (cepstral coefficients 1..12, scaled by
# 1/2), entries 12..24 the MFCC stds, 25 the centred log-F0 mean,
# 26 the F0 std, 27 the centred spectral-centroid mean, 28 the
# centroid std and 29 the centred voiced fraction. The VoiceModel
# decodes the timbre and brightness stats back out of it.
_MFCC_MEAN_SLICE = slice(0, 12)
_MFCC_MEAN_SCALE = 2.0
_CENTROID_MEAN_INDEX = 27
_CENTROID_MEAN_CENTRE = 2000.0
_CENTROID_MEAN_SCALE = 2000.0
_CENTROID_STD_INDEX = 28
_CENTROID_STD_CENTRE = 1000.0
_CENTROID_STD_SCALE = 2000.0


@dataclass
class VoiceModel:
    """A speaker's clonable identity: target pitch, brightness, timbre."""

    name: str
    mean_f0: float
    f0_std: float
    centroid_mean: float
    centroid_std: float
    voiced_fraction: float
    mfcc_mean: np.ndarray
    embedding: SpeakerEmbedding

    def __post_init__(self) -> None:
        if self.mfcc_mean.shape != (12,):
            raise ValueError(f"mfcc_mean must have 12 entries, got {self.mfcc_mean.shape}")
        if self.mean_f0 <= 0:
            raise ValueError("mean_f0 must be positive")

    @classmethod
    def from_profile(cls, profile: SpeakerProfile) -> VoiceModel:
        """Build a voice model from an analysed reference profile."""
        vector = profile.embedding.vector
        return cls(
            name=profile.name,
            mean_f0=profile.mean_f0,
            f0_std=profile.f0_std,
            centroid_mean=float(
                vector[_CENTROID_MEAN_INDEX] * _CENTROID_MEAN_SCALE + _CENTROID_MEAN_CENTRE
            ),
            centroid_std=float(
                vector[_CENTROID_STD_INDEX] * _CENTROID_STD_SCALE + _CENTROID_STD_CENTRE
            ),
            voiced_fraction=profile.voiced_fraction,
            mfcc_mean=np.asarray(vector[_MFCC_MEAN_SLICE] * _MFCC_MEAN_SCALE, dtype=np.float64),
            embedding=profile.embedding,
        )

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "mean_f0": self.mean_f0,
            "f0_std": self.f0_std,
            "centroid_mean": self.centroid_mean,
            "centroid_std": self.centroid_std,
            "voiced_fraction": self.voiced_fraction,
            "mfcc_mean": [float(x) for x in self.mfcc_mean],
            "embedding": {
                "vector": self.embedding.to_list(),
                "mean_f0": self.embedding.mean_f0,
                "f0_std": self.embedding.f0_std,
                "voiced_fraction": self.embedding.voiced_fraction,
            },
        }

    @classmethod
    def from_dict(cls, data: dict) -> VoiceModel:
        embedding = SpeakerEmbedding.from_list(
            data["embedding"]["vector"],
            data["embedding"]["mean_f0"],
            data["embedding"]["f0_std"],
            data["embedding"]["voiced_fraction"],
        )
        return cls(
            name=data["name"],
            mean_f0=data["mean_f0"],
            f0_std=data["f0_std"],
            centroid_mean=data["centroid_mean"],
            centroid_std=data["centroid_std"],
            voiced_fraction=data["voiced_fraction"],
            mfcc_mean=np.asarray(data["mfcc_mean"], dtype=np.float64),
            embedding=embedding,
        )

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2)

    @classmethod
    def load(cls, path: str) -> VoiceModel:
        with open(path, encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))


def describe_model(model: VoiceModel) -> str:
    """One-line human-readable summary of a voice model."""
    return (
        f"Voice model {model.name!r}: target pitch {model.mean_f0:.0f} Hz "
        f"(±{model.f0_std:.0f}), brightness {model.centroid_mean:.0f} Hz, "
        f"{model.voiced_fraction:.0%} voiced."
    )


# --- Pitch shifting (Laroche phase vocoder) ---------------------------

# A pitch shift by ``ratio`` is a time-stretch by ``ratio`` followed
# by a resample back to the original length: the stretch keeps the
# pitch and changes the duration, the resample restores the duration
# and moves the pitch by ``ratio``.
_N_FFT = 1024
_HOP = 256


def _stft(samples: np.ndarray, n_fft: int = _N_FFT, hop: int = _HOP) -> np.ndarray:
    """Hann-windowed rFFT frames, shape ``(n_frames, n_fft // 2 + 1)``."""
    window = np.hanning(n_fft).astype(np.float64)
    n_frames = 1 + max(0, int(np.ceil((len(samples) - n_fft) / hop))) if len(samples) > n_fft else 1
    padded_len = n_fft + (n_frames - 1) * hop
    padded = np.zeros(padded_len, dtype=np.float64)
    padded[: len(samples)] = samples
    indices = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = padded[indices] * window
    return np.fft.rfft(frames, n=n_fft, axis=1)


def _istft(frames: np.ndarray, n_fft: int = _N_FFT, hop: int = _HOP) -> np.ndarray:
    """Overlap-add inverse of :func:`_stft`, window-normalised."""
    window = np.hanning(n_fft).astype(np.float64)
    n_frames = len(frames)
    expected_len = n_fft + (n_frames - 1) * hop
    signal = np.zeros(expected_len, dtype=np.float64)
    envelope = np.zeros(expected_len, dtype=np.float64)
    time_frames = np.fft.irfft(frames, n=n_fft, axis=1) * window
    for n in range(n_frames):
        start = n * hop
        signal[start : start + n_fft] += time_frames[n]
        envelope[start : start + n_fft] += window**2
    nonzero = envelope > 1e-3
    signal[nonzero] /= envelope[nonzero]
    return signal.astype(np.float32)


def _time_stretch(samples: np.ndarray, factor: float) -> np.ndarray:
    """Stretch audio by ``factor`` (>1 is longer) with a phase vocoder.

    Magnitude spectra are interpolated between analysis frames while
    the phase is advanced at the measured instantaneous frequency,
    so the pitch is preserved and only the duration changes.
    """
    if factor <= 0:
        raise ValueError(f"time-stretch factor must be positive, got {factor}")
    if len(samples) == 0:
        return samples.astype(np.float32, copy=True)
    spectrum = _stft(samples)
    n_frames, n_bins = spectrum.shape
    n_fft = _N_FFT
    hop = _HOP
    expected_advance = 2.0 * np.pi * hop * np.arange(n_bins) / n_fft
    n_out = max(1, int(np.ceil(n_frames * factor)))
    stretched = np.zeros((n_out, n_bins), dtype=np.complex128)
    phase = np.angle(spectrum[0])
    stretched[0] = np.abs(spectrum[0]) * np.exp(1j * phase)
    step = 1.0 / factor
    for n in range(1, n_out):
        position = n * step
        idx = min(int(position), n_frames - 2) if n_frames > 1 else 0
        frac = min(max(position - idx, 0.0), 1.0) if n_frames > 1 else 0.0
        magnitude = (1.0 - frac) * np.abs(spectrum[idx]) + frac * np.abs(spectrum[idx + 1])
        delta = np.angle(spectrum[idx + 1] * np.conj(spectrum[idx])) - expected_advance
        delta = (delta + np.pi) % (2.0 * np.pi) - np.pi
        true_freq = (expected_advance + delta) / hop
        phase = phase + true_freq * hop
        stretched[n] = magnitude * np.exp(1j * phase)
    return _istft(stretched)


def pitch_shift(samples: np.ndarray, sample_rate: int, ratio: float) -> np.ndarray:
    """Shift pitch by ``ratio`` (>1 raises pitch), duration preserved.

    Raises ``ValueError`` for non-positive ratios or empty input.
    """
    if ratio <= 0:
        raise ValueError(f"pitch-shift ratio must be positive, got {ratio}")
    if len(samples) == 0:
        raise ValueError("cannot pitch-shift empty audio")
    if ratio == 1.0:
        return samples.astype(np.float32, copy=True)
    stretched = _time_stretch(samples, ratio)
    # Resample the stretched signal back to the original length: the
    # duration change cancels and the pitch change stays.
    positions = np.linspace(0, len(stretched) - 1, len(samples))
    return np.interp(positions, np.arange(len(stretched)), stretched).astype(np.float32)
