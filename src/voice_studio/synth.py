"""Synthetic voices for tests and demos.

No real recordings ship with the repo, so tests and the demo build
their voices from first principles: a harmonic stack at the
speaker's pitch, shaped by formant resonances, with a syllable
rhythm. Two speakers differ in base pitch and formant placement,
which is exactly what the embedding is supposed to pick up.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_HARMONICS = 12


@dataclass(frozen=True)
class SpeakerSpec:
    """The vocal identity of a synthetic speaker."""

    name: str
    base_f0: float
    formants: tuple[float, float, float]
    noise_level: float = 0.01


SPEAKER_A = SpeakerSpec("speaker-a", base_f0=120.0, formants=(700.0, 1200.0, 2600.0))
SPEAKER_B = SpeakerSpec("speaker-b", base_f0=205.0, formants=(500.0, 1500.0, 2900.0))


def _formant_weight(freqs: np.ndarray, formants: tuple[float, float, float]) -> np.ndarray:
    """Resonance boost for harmonics near a formant frequency."""
    weight = np.zeros_like(freqs)
    for formant in formants:
        weight += np.exp(-0.5 * ((freqs - formant) / (0.3 * formant)) ** 2)
    return weight


def synthesize_utterance(
    spec: SpeakerSpec,
    duration_s: float = 3.0,
    seed: int = 0,
    sample_rate: int = 16000,
) -> np.ndarray:
    """Generate one utterance in ``spec``'s voice as float32 samples."""
    rng = np.random.default_rng(seed)
    n_samples = int(duration_s * sample_rate)
    signal = np.zeros(n_samples, dtype=np.float64)
    position = 0
    f0 = spec.base_f0
    while position < n_samples:
        # Syllable: 120–300 ms of sound, then a 40–120 ms pause.
        syllable_len = int(rng.uniform(0.12, 0.30) * sample_rate)
        syllable_len = min(syllable_len, n_samples - position)
        if syllable_len <= 0:
            break
        # Pitch wanders a little from syllable to syllable.
        f0 = float(np.clip(f0 * rng.uniform(0.92, 1.08), spec.base_f0 * 0.8, spec.base_f0 * 1.25))
        t = np.arange(syllable_len, dtype=np.float64) / sample_rate
        harmonics = np.arange(1, N_HARMONICS + 1, dtype=np.float64)
        freqs = harmonics * f0
        weights = _formant_weight(freqs, spec.formants) / harmonics
        phases = rng.uniform(0, 2 * np.pi, size=N_HARMONICS)
        # Harmonic stack: sin(2*pi*f*t + phase) weighted by formants.
        syllable = (
            weights[:, None] * np.sin(2 * np.pi * freqs[:, None] * t[None, :] + phases[:, None])
        ).sum(axis=0)
        # Syllable envelope: quick attack, gentle decay.
        envelope = np.minimum(1.0, t / 0.03) * np.exp(-1.5 * t / max(t[-1], 1e-6))
        signal[position : position + syllable_len] += syllable * envelope
        position += syllable_len
        pause_len = int(rng.uniform(0.04, 0.12) * sample_rate)
        position += min(pause_len, n_samples - position)
    signal += rng.normal(0, spec.noise_level, size=n_samples)
    peak = np.max(np.abs(signal))
    if peak > 0:
        signal *= 0.8 / peak
    return signal.astype(np.float32)
