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
