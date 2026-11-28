"""Reference voice analysis: turn a short clip into a speaker profile.

``analyze_reference`` is the whole pipeline in one call — load, resample,
normalise, trim silence, extract features, pool them into an embedding —
and the result is a small, portable ``SpeakerProfile`` (an embedding plus
metadata, no raw audio) that the voice library can store.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

from voice_studio.audio import (
    TARGET_SAMPLE_RATE,
    frame_signal,
    load_wav,
    peak_normalize,
    resample,
    trim_silence,
)
from voice_studio.embedding import SpeakerEmbedding, embed_features
from voice_studio.features import mfcc, pitch_track, spectral_centroid

MIN_REFERENCE_SECONDS = 1.0


@dataclass
class SpeakerProfile:
    """A cloned voice's portable identity: embedding + measurements."""

    name: str
    source_path: str
    sample_rate: int
    duration_s: float
    voiced_fraction: float
    mean_f0: float
    f0_std: float
    embedding: SpeakerEmbedding

    def to_dict(self) -> dict:
        data = asdict(self)
        data["embedding"] = {
            "vector": self.embedding.to_list(),
            "mean_f0": self.embedding.mean_f0,
            "f0_std": self.embedding.f0_std,
            "voiced_fraction": self.embedding.voiced_fraction,
        }
        return data

    @classmethod
    def from_dict(cls, data: dict) -> SpeakerProfile:
        emb = SpeakerEmbedding.from_list(
            data["embedding"]["vector"],
            data["embedding"]["mean_f0"],
            data["embedding"]["f0_std"],
            data["embedding"]["voiced_fraction"],
        )
        return cls(
            name=data["name"],
            source_path=data["source_path"],
            sample_rate=data["sample_rate"],
            duration_s=data["duration_s"],
            voiced_fraction=data["voiced_fraction"],
            mean_f0=data["mean_f0"],
            f0_std=data["f0_std"],
            embedding=emb,
        )

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2)

    @classmethod
    def load(cls, path: str) -> SpeakerProfile:
        with open(path, encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))


@dataclass
class AnalysisResult:
    """Full analysis output: the profile plus a human-readable summary."""

    profile: SpeakerProfile
    n_frames: int = field(default=0)


def analyze_reference(
    path: str,
    name: str | None = None,
    target_sample_rate: int = TARGET_SAMPLE_RATE,
) -> AnalysisResult:
    """Analyse a reference clip and return its speaker profile.

    Raises ``AudioError`` for unreadable files and ``ValueError`` when
    the clip is too short or contains no usable speech.
    """
    samples, sample_rate = load_wav(path)
    if sample_rate != target_sample_rate:
        samples = resample(samples, sample_rate, target_sample_rate)
    samples = peak_normalize(samples)
    trimmed = trim_silence(samples, target_sample_rate)
    if len(trimmed) / target_sample_rate < MIN_REFERENCE_SECONDS:
        raise ValueError(
            f"reference clip {path!r} has less than {MIN_REFERENCE_SECONDS:.0f}s "
            "of usable speech after silence trimming"
        )
    frames = frame_signal(trimmed, target_sample_rate)
    if len(frames) == 0:
        raise ValueError(f"reference clip {path!r} produced no analysis frames")
    coeffs = mfcc(frames, target_sample_rate)
    f0s = pitch_track(frames, target_sample_rate)
    centroids = spectral_centroid(frames, target_sample_rate)
    embedding = embed_features(coeffs, f0s, centroids)
    profile = SpeakerProfile(
        name=name or path.rsplit("/", 1)[-1],
        source_path=path,
        sample_rate=target_sample_rate,
        duration_s=len(trimmed) / target_sample_rate,
        voiced_fraction=embedding.voiced_fraction,
        mean_f0=embedding.mean_f0,
        f0_std=embedding.f0_std,
        embedding=embedding,
    )
    return AnalysisResult(profile=profile, n_frames=len(frames))


def describe(profile: SpeakerProfile) -> str:
    """One-paragraph human-readable summary of a speaker profile."""
    return (
        f"Voice {profile.name!r}: {profile.duration_s:.1f}s of reference audio, "
        f"mean pitch {profile.mean_f0:.0f} Hz (±{profile.f0_std:.0f}), "
        f"{profile.voiced_fraction:.0%} of frames voiced."
    )
