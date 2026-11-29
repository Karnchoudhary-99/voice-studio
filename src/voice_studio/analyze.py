"""Reference voice analysis: turn a short clip into a speaker profile.

``analyze_reference`` is the whole pipeline in one call — load, resample,
normalise, trim silence, extract features, pool them into an embedding —
and the result is a small, portable ``SpeakerProfile`` (an embedding plus
metadata, no raw audio) that the voice library can store.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

import numpy as np

from voice_studio.audio import (
    TARGET_SAMPLE_RATE,
    condition_reference,
    frame_signal,
    load_wav,
    peak_normalize,
    resample,
    trim_silence,
)
from voice_studio.embedding import SpeakerEmbedding, average_embeddings, embed_features
from voice_studio.features import mfcc, pitch_track, spectral_centroid
from voice_studio.quality import ReferenceQuality, assess_reference

MIN_REFERENCE_SECONDS = 1.0
MIN_MULTI_REFERENCE_SECONDS = 0.5

_VERDICT_RANK = {"excellent": 0, "good": 1, "usable": 2, "poor": 3}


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
    n_references: int = 1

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
            n_references=data.get("n_references", 1),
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
    """Full analysis output: the profile plus a human-readable summary.

    ``quality`` scores the recording the profile was built from
    (``qualities`` holds one entry per clip for multi-reference
    analysis; ``quality`` is the worst of them, so a single bad
    clip in the set is never hidden by the average).
    """

    profile: SpeakerProfile
    n_frames: int = field(default=0)
    quality: ReferenceQuality | None = None
    qualities: tuple[ReferenceQuality, ...] = ()


def _embed_trimmed(trimmed, sample_rate: int) -> tuple[SpeakerEmbedding, int]:
    """Embed trimmed speech frames; raises when there are none."""
    frames = frame_signal(trimmed, sample_rate)
    if len(frames) == 0:
        raise ValueError("reference clip produced no analysis frames")
    coeffs = mfcc(frames, sample_rate)
    f0s = pitch_track(frames, sample_rate)
    centroids = spectral_centroid(frames, sample_rate)
    return embed_features(coeffs, f0s, centroids), len(frames)


def _load_conditioned(path: str, target_sample_rate: int, denoise: bool):
    """Load a clip, resample, and condition it for analysis.

    Returns ``(trimmed_samples, duration_s, quality)``. The quality
    is assessed on the raw recording as given — conditioning (denoise
    + levelling) would hide the very flaws the report should catch.
    """
    samples, sample_rate = load_wav(path)
    if sample_rate != target_sample_rate:
        samples = resample(samples, sample_rate, target_sample_rate)
    quality = assess_reference(samples, target_sample_rate)
    if denoise:
        trimmed = condition_reference(samples, target_sample_rate, denoise=True)
    else:
        trimmed = trim_silence(peak_normalize(samples), target_sample_rate)
    return trimmed, len(trimmed) / target_sample_rate, quality


def _make_profile(
    embedding: SpeakerEmbedding,
    name: str,
    source_path: str,
    duration_s: float,
    target_sample_rate: int,
    n_references: int = 1,
) -> SpeakerProfile:
    """Build a profile from an embedding and its measurements."""
    return SpeakerProfile(
        name=name,
        source_path=source_path,
        sample_rate=target_sample_rate,
        duration_s=duration_s,
        voiced_fraction=embedding.voiced_fraction,
        mean_f0=embedding.mean_f0,
        f0_std=embedding.f0_std,
        embedding=embedding,
        n_references=n_references,
    )


def analyze_samples(
    samples: np.ndarray,
    sample_rate: int,
    name: str | None = None,
    target_sample_rate: int = TARGET_SAMPLE_RATE,
    denoise: bool = False,
    source_path: str = "in-memory",
) -> AnalysisResult:
    """Analyse raw samples into a speaker profile (no file involved).

    Same pipeline as :func:`analyze_reference` — resample, condition,
    trim silence, embed — for callers that already hold audio in
    memory (the HTTP API, tests). Raises ``ValueError`` when the clip
    is too short or contains no usable speech.
    """
    if sample_rate != target_sample_rate:
        samples = resample(samples, sample_rate, target_sample_rate)
    quality = assess_reference(samples, target_sample_rate)
    if denoise:
        trimmed = condition_reference(samples, target_sample_rate, denoise=True)
    else:
        trimmed = trim_silence(peak_normalize(samples), target_sample_rate)
    duration_s = len(trimmed) / target_sample_rate
    if duration_s < MIN_REFERENCE_SECONDS:
        raise ValueError(
            f"reference clip {source_path!r} has less than {MIN_REFERENCE_SECONDS:.0f}s "
            "of usable speech after silence trimming"
        )
    embedding, n_frames = _embed_trimmed(trimmed, target_sample_rate)
    profile = _make_profile(
        embedding,
        name or source_path.rsplit("/", 1)[-1],
        source_path,
        duration_s,
        target_sample_rate,
    )
    return AnalysisResult(profile=profile, n_frames=n_frames, quality=quality, qualities=(quality,))


def analyze_reference(
    path: str,
    name: str | None = None,
    target_sample_rate: int = TARGET_SAMPLE_RATE,
    denoise: bool = False,
) -> AnalysisResult:
    """Analyse a reference clip and return its speaker profile.

    Raises ``AudioError`` for unreadable files and ``ValueError`` when
    the clip is too short or contains no usable speech. Pass
    ``denoise=True`` to gate out steady background noise and level
    the clip first — useful for phone recordings; off by default so
    clean studio clips are analysed untouched.
    """
    samples, sample_rate = load_wav(path)
    return analyze_samples(
        samples,
        sample_rate,
        name=name,
        target_sample_rate=target_sample_rate,
        denoise=denoise,
        source_path=path,
    )


def analyze_references(
    paths: list[str],
    name: str | None = None,
    target_sample_rate: int = TARGET_SAMPLE_RATE,
    denoise: bool = True,
) -> AnalysisResult:
    """Analyse several clips of the same voice into one profile.

    Each clip is conditioned (denoised + levelled) and embedded on
    its own, then the embeddings are averaged with weights by usable
    duration — per-clip noise and sentence variation partly cancel,
    so the averaged profile is a steadier fingerprint than any
    single clip. Every clip must hold at least
    ``MIN_MULTI_REFERENCE_SECONDS`` of usable speech; a clip that
    does not is rejected by name instead of silently dragging the
    average down.
    """
    if not paths:
        raise ValueError("at least one reference clip is required")
    embeddings: list[SpeakerEmbedding] = []
    durations: list[float] = []
    qualities: list[ReferenceQuality] = []
    total_frames = 0
    for path in paths:
        trimmed, duration_s, quality = _load_conditioned(path, target_sample_rate, denoise)
        qualities.append(quality)
        if duration_s < MIN_MULTI_REFERENCE_SECONDS:
            raise ValueError(
                f"reference clip {path!r} has less than "
                f"{MIN_MULTI_REFERENCE_SECONDS:.1f}s of usable speech "
                "after silence trimming"
            )
        embedding, n_frames = _embed_trimmed(trimmed, target_sample_rate)
        embeddings.append(embedding)
        durations.append(duration_s)
        total_frames += n_frames
    embedding = average_embeddings(embeddings, weights=durations)
    profile = SpeakerProfile(
        name=name or paths[0].rsplit("/", 1)[-1],
        source_path=paths[0],
        sample_rate=target_sample_rate,
        duration_s=float(sum(durations)),
        voiced_fraction=embedding.voiced_fraction,
        mean_f0=embedding.mean_f0,
        f0_std=embedding.f0_std,
        embedding=embedding,
        n_references=len(paths),
    )
    worst = max(qualities, key=lambda q: _VERDICT_RANK[q.verdict])
    return AnalysisResult(
        profile=profile,
        n_frames=total_frames,
        quality=worst,
        qualities=tuple(qualities),
    )


def describe(profile: SpeakerProfile) -> str:
    """One-paragraph human-readable summary of a speaker profile."""
    refs = f" from {profile.n_references} reference clips" if profile.n_references > 1 else ""
    return (
        f"Voice {profile.name!r}: {profile.duration_s:.1f}s of reference audio{refs}, "
        f"mean pitch {profile.mean_f0:.0f} Hz (±{profile.f0_std:.0f}), "
        f"{profile.voiced_fraction:.0%} of frames voiced."
    )
