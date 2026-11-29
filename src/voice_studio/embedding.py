"""Speaker embeddings: fixed-size voice fingerprints from frame features.

A reference clip becomes one L2-normalised vector: the mean and
standard deviation of its MFCCs (timbre), the mean and spread of its
pitch track (intonation), and the mean and spread of its spectral
centroid (brightness), plus the fraction of frames that are voiced.
Two clips of the same voice should land close together in cosine
space; different voices land further apart.

Two scaling choices keep the comparison honest. Cepstral
coefficient 1 (broad spectral tilt, dominated by recording
conditions rather than the speaker) is dropped from the mean block,
and each scalar stat is centred on a typical value — otherwise the
parts every voice shares (a loud MFCC-1 mean, ~2 kHz centroid,
~2/3 voiced frames) inflate every cosine toward 1 and drown the
differences that actually separate speakers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# 12 MFCC means (coeff 1 dropped) + 13 MFCC stds + F0 mean/std
# + centroid mean/std + voiced fraction.
EMBEDDING_DIM = 12 + 13 + 2 + 2 + 1


@dataclass
class SpeakerEmbedding:
    """A unit-length fingerprint of one speaker's voice."""

    vector: np.ndarray
    mean_f0: float
    f0_std: float
    voiced_fraction: float

    def __post_init__(self) -> None:
        if self.vector.shape != (EMBEDDING_DIM,):
            raise ValueError(f"embedding must have {EMBEDDING_DIM} dims, got {self.vector.shape}")
        norm = float(np.linalg.norm(self.vector))
        if norm == 0.0:
            raise ValueError("embedding vector must not be all zeros")

    def to_list(self) -> list[float]:
        return [float(x) for x in self.vector]

    @classmethod
    def from_list(
        cls, values: list[float], mean_f0: float, f0_std: float, voiced_fraction: float
    ) -> SpeakerEmbedding:
        return cls(
            vector=np.asarray(values, dtype=np.float64),
            mean_f0=mean_f0,
            f0_std=f0_std,
            voiced_fraction=voiced_fraction,
        )


def embed_features(
    mfccs: np.ndarray,
    f0s: np.ndarray,
    centroids: np.ndarray,
) -> SpeakerEmbedding:
    """Pool frame-level features into a normalised speaker embedding.

    MFCC means/stds are scaled so the timbre block dominates without
    drowning the prosody stats; F0 is log-scaled so a 100 Hz vs 200 Hz
    gap counts like a 200 Hz vs 400 Hz gap. Scalar stats are centred
    on typical values (see the module docstring) so that the parts
    every voice shares do not inflate cosine similarity.
    """
    if len(mfccs) == 0:
        raise ValueError("cannot embed zero frames")
    voiced = f0s > 0
    voiced_fraction = float(np.mean(voiced)) if len(f0s) else 0.0
    voiced_f0 = f0s[voiced] if np.any(voiced) else np.array([0.0])
    log_f0 = np.log(np.maximum(voiced_f0, 1.0))
    mean_f0 = float(np.mean(voiced_f0))
    f0_std = float(np.std(voiced_f0))
    mfcc_mean = np.mean(mfccs, axis=0)
    mfcc_std = np.std(mfccs, axis=0)
    centroid_mean = float(np.mean(centroids))
    centroid_std = float(np.std(centroids))
    vector = np.concatenate(
        [
            mfcc_mean[1:] / 2.0,
            mfcc_std / 2.0,
            [np.mean(log_f0) - np.log(100.0), f0_std / 20.0],
            [(centroid_mean - 2000.0) / 2000.0, (centroid_std - 1000.0) / 2000.0],
            [voiced_fraction - 0.65],
        ]
    ).astype(np.float64)
    vector /= np.linalg.norm(vector)
    return SpeakerEmbedding(
        vector=vector,
        mean_f0=mean_f0,
        f0_std=f0_std,
        voiced_fraction=voiced_fraction,
    )


def cosine_similarity(a: SpeakerEmbedding, b: SpeakerEmbedding) -> float:
    """Cosine similarity in [-1, 1]; 1.0 means identical voices."""
    return float(np.dot(a.vector, b.vector))


def average_embeddings(
    embeddings: list[SpeakerEmbedding],
    weights: list[float] | None = None,
) -> SpeakerEmbedding:
    """Average several embeddings of the same voice into one profile.

    The unit vectors are averaged (duration-weighted when ``weights``
    are given) and renormalised, so random per-clip variation —
    different sentences, recording noise — partly cancels while the
    speaker's stable timbre survives. The scalar stats are the same
    weighted average of the per-clip stats.
    """
    if not embeddings:
        raise ValueError("cannot average zero embeddings")
    if weights is None:
        weights = [1.0] * len(embeddings)
    if len(weights) != len(embeddings):
        raise ValueError("weights must match the number of embeddings")
    total = float(sum(weights))
    if total <= 0.0:
        raise ValueError("weights must sum to a positive value")
    scaled = [w / total for w in weights]
    vector = sum(w * emb.vector for w, emb in zip(scaled, embeddings))
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        raise ValueError("averaged embedding vector is all zeros")
    return SpeakerEmbedding(
        vector=vector / norm,
        mean_f0=float(sum(w * emb.mean_f0 for w, emb in zip(scaled, embeddings))),
        f0_std=float(sum(w * emb.f0_std for w, emb in zip(scaled, embeddings))),
        voiced_fraction=float(sum(w * emb.voiced_fraction for w, emb in zip(scaled, embeddings))),
    )


def embed_samples(samples: np.ndarray, sample_rate: int = 16000) -> SpeakerEmbedding:
    """Embed raw audio directly, without writing it to a file first.

    Used to score cloned audio against a reference profile: the
    clone pipeline works on in-memory samples, and this keeps the
    similarity check on the same code path as file analysis.
    """
    from voice_studio.audio import frame_signal
    from voice_studio.features import mfcc, pitch_track, spectral_centroid

    frames = frame_signal(samples, sample_rate)
    if len(frames) == 0:
        raise ValueError("cannot embed audio with no frames")
    coeffs = mfcc(frames, sample_rate)
    f0s = pitch_track(frames, sample_rate)
    centroids = spectral_centroid(frames, sample_rate)
    return embed_features(coeffs, f0s, centroids)
