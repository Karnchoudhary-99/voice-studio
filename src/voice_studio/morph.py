"""Voice morphing: blend two speaker profiles into a new voice.

A cloned voice is a point in embedding space, so the space
between two voices is a voice too. Morphing interpolates two
speaker profiles — timbre by spherical interpolation (slerp) of
their unit embedding vectors, pitch in the log domain (a 120 Hz
to 240 Hz blend should sit at 170 Hz, the geometric mean, not
180 Hz) — and returns a new profile that can be cloned, spoken,
saved to the library, or morphed again.

The weight is the blend: 0.0 is entirely the first voice, 1.0
entirely the second, 0.5 exactly halfway. The morphed profile
keeps both parents' names in its source path so the blend is
traceable back to the voices it came from.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from voice_studio.analyze import SpeakerProfile
from voice_studio.clone import VoiceModel
from voice_studio.embedding import SpeakerEmbedding, cosine_similarity


def slerp(a: np.ndarray, b: np.ndarray, weight: float) -> np.ndarray:
    """Spherical interpolation between two unit vectors.

    ``weight`` 0.0 returns ``a`` and 1.0 returns ``b``; halfway
    points travel along the great circle, so the blend keeps unit
    length instead of dipping through the interior the way a
    straight-line interpolation would. Near-parallel vectors fall
    back to a renormalised linear blend (the angle is too small
    for the spherical formula to be stable).
    """
    if not 0.0 <= weight <= 1.0:
        raise ValueError(f"weight must be in [0, 1], got {weight}")
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 0.9995:
        blended = (1.0 - weight) * a + weight * b
        return blended / np.linalg.norm(blended)
    angle = math.acos(dot)
    sin_angle = math.sin(angle)
    return (
        math.sin((1.0 - weight) * angle) / sin_angle * a + math.sin(weight * angle) / sin_angle * b
    )


def morph_embeddings(a: SpeakerEmbedding, b: SpeakerEmbedding, weight: float) -> SpeakerEmbedding:
    """Blend two speaker embeddings into one (slerp + averaged stats)."""
    vector = slerp(a.vector, b.vector, weight)
    return SpeakerEmbedding(
        vector=vector,
        mean_f0=float(
            math.exp((1.0 - weight) * math.log(a.mean_f0) + weight * math.log(b.mean_f0))
        ),
        f0_std=float((1.0 - weight) * a.f0_std + weight * b.f0_std),
        voiced_fraction=float((1.0 - weight) * a.voiced_fraction + weight * b.voiced_fraction),
    )


@dataclass
class MorphResult:
    """A morphed profile plus how close it sits to each parent."""

    profile: SpeakerProfile
    weight: float
    similarity_to_first: float
    similarity_to_second: float

    def describe(self) -> str:
        return (
            f"Voice {self.profile.name!r}: blend of {self.profile.source_path} "
            f"at weight {self.weight:.2f} — similarity "
            f"{self.similarity_to_first:.3f} to the first voice, "
            f"{self.similarity_to_second:.3f} to the second"
        )


def morph_profiles(
    first: SpeakerProfile,
    second: SpeakerProfile,
    weight: float,
    name: str | None = None,
) -> MorphResult:
    """Blend two speaker profiles into a new voice.

    Raises ``ValueError`` for a weight outside [0, 1]. The morphed
    profile's duration is the weighted sum of the parents' (a
    blend of two 3 s references is still a 3 s reference), and its
    reference count is the sum, so the library knows it came from
    more than one clip.
    """
    if not 0.0 <= weight <= 1.0:
        raise ValueError(f"weight must be in [0, 1], got {weight}")
    embedding = morph_embeddings(first.embedding, second.embedding, weight)
    profile = SpeakerProfile(
        name=name or f"{first.name}-{second.name}-blend",
        source_path=f"{first.source_path} + {second.source_path}",
        sample_rate=first.sample_rate,
        duration_s=(1.0 - weight) * first.duration_s + weight * second.duration_s,
        voiced_fraction=embedding.voiced_fraction,
        mean_f0=embedding.mean_f0,
        f0_std=embedding.f0_std,
        embedding=embedding,
        n_references=first.n_references + second.n_references,
    )
    return MorphResult(
        profile=profile,
        weight=weight,
        similarity_to_first=float(cosine_similarity(embedding, first.embedding)),
        similarity_to_second=float(cosine_similarity(embedding, second.embedding)),
    )


def morph_models(first: VoiceModel, second: VoiceModel, weight: float) -> VoiceModel:
    """Blend two voice models (the clonable form of a morph).

    Builds the morphed speaker profile from the models' names and
    embeddings, then decodes it back into a voice model — the same
    code path ``clone_voice`` and ``speak`` already consume.
    """
    first_profile = SpeakerProfile(
        name=first.name,
        source_path=first.name,
        sample_rate=16000,
        duration_s=3.0,
        voiced_fraction=first.voiced_fraction,
        mean_f0=first.mean_f0,
        f0_std=first.f0_std,
        embedding=first.embedding,
    )
    second_profile = SpeakerProfile(
        name=second.name,
        source_path=second.name,
        sample_rate=16000,
        duration_s=3.0,
        voiced_fraction=second.voiced_fraction,
        mean_f0=second.mean_f0,
        f0_std=second.f0_std,
        embedding=second.embedding,
    )
    morphed = morph_profiles(first_profile, second_profile, weight).profile
    return VoiceModel.from_profile(morphed)
