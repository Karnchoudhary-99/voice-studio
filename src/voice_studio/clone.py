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
from voice_studio.audio import frame_signal, peak_normalize
from voice_studio.embedding import SpeakerEmbedding
from voice_studio.features import (
    dct_matrix,
    hz_to_mel,
    mel_to_hz,
    pitch_track,
    spectral_centroid,
    spectral_envelope,
)
from voice_studio.synth import SpeakerSpec, synthesize_utterance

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


# --- Formant-preserving pitch shift -------------------------------------

# The plain phase vocoder moves the whole spectrum with the pitch, so
# the formants — the resonances that make a voice recognisable — move
# too: a 0.5x shift drags a 1500 Hz formant down to 750 Hz and the
# clone stops sounding like either speaker. The fix is an envelope
# correction: after the plain shift, each frame's magnitude is
# re-shaped by the ratio of the original frame's spectral envelope
# to the shifted frame's, so the harmonics sit at the new pitch
# while the resonance peaks stay where the source put them.
# The gain is clamped so a spectral valley can never be boosted or
# cut into an artifact.
_ENVELOPE_GAIN_MIN = 0.25
_ENVELOPE_GAIN_MAX = 4.0


def formant_preserving_pitch_shift(
    samples: np.ndarray, sample_rate: int, ratio: float
) -> np.ndarray:
    """Shift pitch by ``ratio`` while keeping the formants in place.

    Same contract as :func:`pitch_shift` (duration preserved, raises
    ``ValueError`` for non-positive ratios or empty input), but the
    spectral envelope of the output matches the input's: the pitch
    moves, the resonances do not.
    """
    if ratio <= 0:
        raise ValueError(f"pitch-shift ratio must be positive, got {ratio}")
    if len(samples) == 0:
        raise ValueError("cannot pitch-shift empty audio")
    if ratio == 1.0:
        return samples.astype(np.float32, copy=True)
    shifted = pitch_shift(samples, sample_rate, ratio)
    original_spec = _stft(samples)
    shifted_spec = _stft(shifted)
    n_frames = min(len(original_spec), len(shifted_spec))
    original_spec = original_spec[:n_frames]
    shifted_spec = shifted_spec[:n_frames]
    original_envelope = spectral_envelope(np.abs(original_spec))
    shifted_envelope = spectral_envelope(np.abs(shifted_spec))
    # Floor the denominator per frame so a near-empty spectral valley
    # cannot produce an extreme gain.
    floor = 1e-3 * np.max(shifted_envelope, axis=1, keepdims=True)
    gain = original_envelope / np.maximum(shifted_envelope, floor)
    gain = np.clip(gain, _ENVELOPE_GAIN_MIN, _ENVELOPE_GAIN_MAX)
    corrected = np.abs(shifted_spec) * gain * np.exp(1j * np.angle(shifted_spec))
    output = _istft(corrected)
    return output[: len(samples)].astype(np.float32)


# --- Spectral tilt (timbre matching) ----------------------------------


def _mean_centroid(samples: np.ndarray, sample_rate: int) -> float:
    """Mean spectral centroid in Hz (0.0 for silent/empty audio)."""
    frames = frame_signal(samples, sample_rate)
    if len(frames) == 0:
        return 0.0
    return float(np.mean(spectral_centroid(frames, sample_rate)))


def measure_voice(samples: np.ndarray, sample_rate: int) -> tuple[float, float]:
    """Measure ``(mean voiced F0, mean spectral centroid)`` of audio.

    Pitch is tracked on 50 ms frames: the 25 ms tracker used by
    analysis cannot see F0 below ~100 Hz, because the Hann window
    kills the autocorrelation at a two-period lag.
    """
    if len(samples) == 0:
        raise ValueError("cannot measure empty audio")
    pitch_frames = frame_signal(samples, sample_rate, frame_ms=50.0, hop_ms=10.0)
    f0s = pitch_track(pitch_frames, sample_rate)
    voiced = f0s[f0s > 0]
    mean_f0 = float(np.mean(voiced)) if len(voiced) else 0.0
    return mean_f0, _mean_centroid(samples, sample_rate)


def _apply_tilt(samples: np.ndarray, sample_rate: int, slope: float) -> np.ndarray:
    """Apply an exponential spectral tilt: ``slope`` > 0 brightens.

    The gain rises smoothly from ``exp(-slope/2)`` at DC to
    ``exp(+slope/2)`` at Nyquist, so the tilt never creates a
    discontinuity in the spectrum.
    """
    spectrum = np.fft.rfft(samples.astype(np.float64))
    freqs = np.fft.rfftfreq(len(samples), 1.0 / sample_rate)
    gain = np.exp(slope * (freqs / (sample_rate / 2.0) - 0.5))
    return np.fft.irfft(spectrum * gain, n=len(samples)).astype(np.float32)


def spectral_tilt(samples: np.ndarray, sample_rate: int, target_centroid: float) -> np.ndarray:
    """Tilt the spectrum so brightness approaches ``target_centroid``.

    Tries a grid of tilt slopes and keeps the one whose measured
    centroid lands closest to the target; returns the input unchanged
    when either centroid is unmeasurable.
    """
    if len(samples) == 0:
        raise ValueError("cannot tilt empty audio")
    current = _mean_centroid(samples, sample_rate)
    if current <= 0 or target_centroid <= 0:
        return samples.astype(np.float32, copy=True)
    best = samples.astype(np.float32, copy=True)
    best_error = abs(current - target_centroid)
    # The grid reaches ±4: a downward pitch shift halves the spectrum,
    # so the tilt needs a strong brightening slope to pull the centroid
    # back up to the target (a ±2.5 grid left B->A clones 16% dark).
    for slope in np.linspace(-4.0, 4.0, 33):
        candidate = _apply_tilt(samples, sample_rate, float(slope))
        error = abs(_mean_centroid(candidate, sample_rate) - target_centroid)
        if error < best_error:
            best, best_error = candidate, error
    return best


# --- Timbre matching (move formants toward the target) ------------------

# Formant preservation holds the *source's* resonances in place, but
# the target speaker's formants sit somewhere else — that is why B->A
# still trails A->B. The model's MFCC means carry the target's
# average spectral shape, so it can be reconstructed (inverse DCT
# back to log-mel, then interpolated onto the linear-frequency grid)
# and the clone's envelope reshaped toward it. The reconstruction is
# coarse — 12 cepstral coefficients, no energy coefficient (the
# embedding drops it) and no broad tilt (coefficient 1 is dropped
# too, the tilt stage owns brightness) — so the envelope is used
# shape-only: it is normalised to unit geometric mean and each frame
# is re-levelled to its own mean before the gain is computed.
_N_MELS = 40
_N_CEPSTRA = 14  # DCT coefficients 0..13; the model stores 2..13.


def target_spectral_envelope(
    model: VoiceModel, n_bins: int = _N_FFT // 2 + 1, sample_rate: int = 16000
) -> np.ndarray:
    """Reconstruct the model's average spectral envelope from its MFCCs.

    Returns a shape-only envelope (unit geometric mean) over
    ``n_bins`` linear-frequency bins. Raises ``ValueError`` for a
    non-positive bin count.
    """
    if n_bins < 2:
        raise ValueError(f"need at least 2 frequency bins, got {n_bins}")
    dct = dct_matrix(_N_MELS, _N_CEPSTRA)
    cepstra = np.zeros(_N_CEPSTRA, dtype=np.float64)
    cepstra[2:] = model.mfcc_mean
    log_mel = cepstra @ dct
    mel_points = np.linspace(hz_to_mel(0.0), hz_to_mel(sample_rate / 2.0), _N_MELS + 2)
    centres = mel_to_hz(mel_points[1 : _N_MELS + 1])
    freqs = np.fft.rfftfreq(2 * (n_bins - 1), 1.0 / sample_rate)
    log_envelope = np.interp(freqs, centres, log_mel)
    envelope = np.exp(log_envelope)
    return envelope / np.exp(np.mean(np.log(envelope)))


def timbre_match(samples: np.ndarray, sample_rate: int, model: VoiceModel) -> np.ndarray:
    """Reshape audio's spectral envelope toward the model's timbre.

    Magnitude-only correction (phase untouched, so pitch and timing
    are preserved): each frame's cepstral envelope is replaced by
    the target envelope at the frame's own level, with the gain
    clamped to [0.25, 4.0]. Raises ``ValueError`` for empty input.
    """
    if len(samples) == 0:
        raise ValueError("cannot timbre-match empty audio")
    spectrum = _stft(samples)
    envelope = spectral_envelope(np.abs(spectrum))
    target = target_spectral_envelope(model, spectrum.shape[1], sample_rate)
    level = np.exp(np.mean(np.log(np.maximum(envelope, 1e-10)), axis=1, keepdims=True))
    floor = 1e-3 * np.max(envelope, axis=1, keepdims=True)
    gain = (target[None, :] * level) / np.maximum(envelope, floor)
    gain = np.clip(gain, _ENVELOPE_GAIN_MIN, _ENVELOPE_GAIN_MAX)
    corrected = np.abs(spectrum) * gain * np.exp(1j * np.angle(spectrum))
    output = _istft(corrected)
    return output[: len(samples)].astype(np.float32)


# --- Cloning -----------------------------------------------------------

MIN_PITCH_RATIO = 0.5
MAX_PITCH_RATIO = 2.0


def clamp_pitch_ratio(ratio: float) -> float:
    """Clamp a pitch ratio to the safe cloning range [0.5, 2.0]."""
    return float(min(max(ratio, MIN_PITCH_RATIO), MAX_PITCH_RATIO))


@dataclass
class CloneResult:
    """A cloned recording plus the measurements that describe it."""

    samples: np.ndarray
    sample_rate: int
    source_f0: float
    target_f0: float
    pitch_ratio: float
    source_centroid: float
    target_centroid: float
    achieved_centroid: float


def clone_voice(
    samples: np.ndarray,
    sample_rate: int,
    model: VoiceModel,
    preserve_formants: bool = True,
    match_timbre: bool = True,
) -> CloneResult:
    """Reshape a base recording toward ``model``'s voice.

    Pitch-shifts the recording to the model's mean F0, reshapes its
    spectral envelope toward the model's timbre, tilts its spectrum
    toward the model's brightness, and peak-normalises. The pitch
    shift preserves the formants by default
    (:func:`formant_preserving_pitch_shift`); pass
    ``preserve_formants=False`` for the plain phase-vocoder shift,
    which moves the resonances with the pitch. Pass
    ``match_timbre=False`` to skip the timbre reshaping.
    Raises ``ValueError`` for empty input.
    """
    if len(samples) == 0:
        raise ValueError("cannot clone empty audio")
    source_f0, source_centroid = measure_voice(samples, sample_rate)
    ratio = 1.0 if source_f0 <= 0 else clamp_pitch_ratio(model.mean_f0 / source_f0)
    if ratio == 1.0:
        shifted = samples.copy()
    elif preserve_formants:
        shifted = formant_preserving_pitch_shift(samples, sample_rate, ratio)
    else:
        shifted = pitch_shift(samples, sample_rate, ratio)
    matched = timbre_match(shifted, sample_rate, model) if match_timbre else shifted
    tilted = spectral_tilt(matched, sample_rate, model.centroid_mean)
    output = peak_normalize(tilted)
    _, achieved_centroid = measure_voice(output, sample_rate)
    return CloneResult(
        samples=output,
        sample_rate=sample_rate,
        source_f0=source_f0,
        target_f0=model.mean_f0,
        pitch_ratio=ratio,
        source_centroid=source_centroid,
        target_centroid=model.centroid_mean,
        achieved_centroid=achieved_centroid,
    )


def adapt_speaker_spec(
    spec: SpeakerSpec,
    model: VoiceModel,
    seed: int = 0,
    sample_rate: int = 16000,
) -> SpeakerSpec:
    """Adapt a base speaker's pitch and formants to ``model``'s voice.

    The base speaker's pitch becomes the model's mean F0 and its
    formants are scaled by the ratio of the target brightness to the
    base speaker's measured brightness (probed on a 1 s utterance,
    clamped to [0.5, 2.0]). Shared by the waveform-clone path and
    the text-to-speech stage.
    """
    probe = synthesize_utterance(spec, duration_s=1.0, seed=seed, sample_rate=sample_rate)
    _, source_centroid = measure_voice(probe, sample_rate)
    scale = 1.0
    if source_centroid > 0 and model.centroid_mean > 0:
        scale = float(min(max(model.centroid_mean / source_centroid, 0.5), 2.0))
    return SpeakerSpec(
        name=f"{spec.name}-as-{model.name}",
        base_f0=model.mean_f0,
        formants=tuple(float(formant * scale) for formant in spec.formants),
        noise_level=spec.noise_level,
    )


def clone_utterance(
    spec: SpeakerSpec,
    model: VoiceModel,
    duration_s: float = 3.0,
    seed: int = 0,
    sample_rate: int = 16000,
) -> tuple[np.ndarray, SpeakerSpec]:
    """Synthesize an utterance in the cloned voice, from parameters.

    The synthesis-side path: the base speaker's pitch becomes the
    model's mean F0 and its formants are scaled by the ratio of the
    target brightness to the base speaker's measured brightness
    (probed on a 1 s utterance, clamped to [0.5, 2.0]). Returns the
    samples and the adapted speaker spec. This is the path the
    text-to-speech stage will drive.
    """
    adapted = adapt_speaker_spec(spec, model, seed=seed, sample_rate=sample_rate)
    samples = synthesize_utterance(adapted, duration_s, seed, sample_rate)
    return samples, adapted
