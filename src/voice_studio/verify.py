"""Speaker verification: is this clip really the claimed voice?

Cloning a voice is only half the story — a studio that hands out
cloned voices also needs to check them. Verification answers one
question: does this test clip match the speaker profile it claims
to be? The score is the same cosine similarity the analysis stage
already measures (same-speaker ~0.96, cross-speaker 0.60-0.74 on
the synthetic voices), and the decision is a threshold on it.

A fixed threshold is a guess, so the module also calibrates one:
given a set of genuine scores (same speaker, different recordings)
and impostor scores (different speakers), it sweeps the threshold
and reports the equal error rate (EER) — the point where the false
accept rate and the false reject rate cross. The EER threshold is
the honest operating point for this embedding, and the demo
measures it on the two built-in synthetic speakers.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from voice_studio.analyze import SpeakerProfile, analyze_reference
from voice_studio.audio import TARGET_SAMPLE_RATE, load_wav, resample, write_wav
from voice_studio.embedding import cosine_similarity, embed_samples
from voice_studio.synth import SPEAKER_A, SPEAKER_B, synthesize_utterance

# The operating point measured by the verification demo on the two
# synthetic speakers (see ``evaluate_verification``): genuine
# similarities sit at 0.96+, impostor at 0.60-0.74, so 0.85 sits
# in the empty band between them.
DEFAULT_VERIFY_THRESHOLD = 0.85


@dataclass
class VerificationResult:
    """One verification decision: score, threshold, accept/reject."""

    similarity: float
    threshold: float
    accepted: bool
    profile_name: str

    @property
    def margin(self) -> float:
        """How far the score sits from the threshold (positive = accept)."""
        return self.similarity - self.threshold

    def describe(self) -> str:
        decision = "accepted" if self.accepted else "rejected"
        return (
            f"Voice {self.profile_name!r}: similarity {self.similarity:.3f} "
            f"vs threshold {self.threshold:.2f} — {decision} "
            f"(margin {self.margin:+.3f})"
        )


def verify_samples(
    samples: np.ndarray,
    sample_rate: int,
    profile: SpeakerProfile,
    threshold: float = DEFAULT_VERIFY_THRESHOLD,
) -> VerificationResult:
    """Verify raw audio against a speaker profile.

    Raises ``ValueError`` for empty input or a threshold outside [0, 1].
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be in [0, 1], got {threshold}")
    if len(samples) == 0:
        raise ValueError("cannot verify empty audio")
    similarity = float(cosine_similarity(embed_samples(samples, sample_rate), profile.embedding))
    return VerificationResult(
        similarity=similarity,
        threshold=threshold,
        accepted=similarity >= threshold,
        profile_name=profile.name,
    )


def verify_file(
    path: str,
    profile: SpeakerProfile,
    threshold: float = DEFAULT_VERIFY_THRESHOLD,
) -> VerificationResult:
    """Verify a WAV file against a speaker profile."""
    samples, sample_rate = load_wav(path)
    if sample_rate != TARGET_SAMPLE_RATE:
        samples = resample(samples, sample_rate, TARGET_SAMPLE_RATE)
    return verify_samples(samples, TARGET_SAMPLE_RATE, profile, threshold)


# --- Error rates ---------------------------------------------------------


def false_accept_rate(impostor_scores: list[float], threshold: float) -> float:
    """Fraction of impostor scores at or above the threshold."""
    if not impostor_scores:
        raise ValueError("need at least one impostor score")
    return float(np.mean([score >= threshold for score in impostor_scores]))


def false_reject_rate(genuine_scores: list[float], threshold: float) -> float:
    """Fraction of genuine scores below the threshold."""
    if not genuine_scores:
        raise ValueError("need at least one genuine score")
    return float(np.mean([score < threshold for score in genuine_scores]))


@dataclass
class ThresholdCalibration:
    """The equal-error operating point for a set of scores."""

    threshold: float
    eer: float
    far: float
    frr: float

    def describe(self) -> str:
        return (
            f"EER threshold {self.threshold:.3f}: EER {self.eer:.1%} "
            f"(FAR {self.far:.1%}, FRR {self.frr:.1%})"
        )


def calibrate_threshold(
    genuine_scores: list[float], impostor_scores: list[float]
) -> ThresholdCalibration:
    """Find the threshold where FAR and FRR cross (the equal error rate).

    Candidate thresholds are the midpoints between consecutive
    sorted scores, plus the extremes, so the sweep always includes
    the point where the two error curves meet. The winner minimises
    ``|FAR - FRR|``; ties break toward the lower EER.
    """
    if not genuine_scores or not impostor_scores:
        raise ValueError("need genuine and impostor scores to calibrate")
    candidates = sorted(set(genuine_scores) | set(impostor_scores))
    thresholds = [candidates[0] - 0.001]
    thresholds += [(a + b) / 2.0 for a, b in itertools.pairwise(candidates)]
    thresholds.append(candidates[-1] + 0.001)
    best: ThresholdCalibration | None = None
    for threshold in thresholds:
        far = false_accept_rate(impostor_scores, threshold)
        frr = false_reject_rate(genuine_scores, threshold)
        eer = (far + frr) / 2.0
        if (
            best is None
            or abs(far - frr) < abs(best.far - best.frr) - 1e-12
            or (abs(abs(far - frr) - abs(best.far - best.frr)) <= 1e-12 and eer < best.eer)
        ):
            best = ThresholdCalibration(threshold=threshold, eer=eer, far=far, frr=frr)
    assert best is not None
    return best


# --- Synthetic calibration -----------------------------------------------


@dataclass
class VerificationReport:
    """Measured verification performance on the synthetic speakers."""

    genuine_scores: list[float] = field(default_factory=list)
    impostor_scores: list[float] = field(default_factory=list)
    calibration: ThresholdCalibration | None = None

    @property
    def mean_genuine(self) -> float:
        return float(np.mean(self.genuine_scores)) if self.genuine_scores else 0.0

    @property
    def mean_impostor(self) -> float:
        return float(np.mean(self.impostor_scores)) if self.impostor_scores else 0.0

    def headline(self) -> str:
        calibration = self.calibration.describe() if self.calibration else "not calibrated"
        return (
            f"{len(self.genuine_scores)} genuine (mean {self.mean_genuine:.3f}), "
            f"{len(self.impostor_scores)} impostor (mean {self.mean_impostor:.3f}); "
            f"{calibration}"
        )


_SPEAKER_SPECS = {"speaker-a": SPEAKER_A, "speaker-b": SPEAKER_B}


def _reference_profile(spec_name: str, seed: int) -> SpeakerProfile:
    """Analyse a 3 s synthetic reference utterance into a profile."""
    spec = _SPEAKER_SPECS[spec_name]
    samples = synthesize_utterance(spec, duration_s=3.0, seed=seed, sample_rate=TARGET_SAMPLE_RATE)
    path = f"/tmp/voice-studio-verify-{spec_name}-{seed}.wav"
    write_wav(path, samples, TARGET_SAMPLE_RATE)
    return analyze_reference(path, name=spec_name).profile


def _test_samples(spec_name: str, seed: int) -> np.ndarray:
    """A fresh 3 s utterance from one synthetic speaker."""
    spec = _SPEAKER_SPECS[spec_name]
    return synthesize_utterance(spec, duration_s=3.0, seed=seed, sample_rate=TARGET_SAMPLE_RATE)


def evaluate_verification(seed: int = 0, n_pairs: int = 5) -> VerificationReport:
    """Measure verification on the two built-in synthetic speakers.

    Genuine scores pair a reference profile with a fresh utterance
    of the same speaker (different seed, so different words and
    pitch wander); impostor scores pair it with the other speaker.
    Both directions are measured, so the report holds ``2 * n_pairs``
    scores of each kind.
    """
    report = VerificationReport()
    for index in range(n_pairs):
        for speaker in ("speaker-a", "speaker-b"):
            other = "speaker-b" if speaker == "speaker-a" else "speaker-a"
            profile = _reference_profile(speaker, seed + index)
            genuine = _test_samples(speaker, seed + 100 + index)
            impostor = _test_samples(other, seed + 100 + index)
            report.genuine_scores.append(
                float(
                    cosine_similarity(embed_samples(genuine, TARGET_SAMPLE_RATE), profile.embedding)
                )
            )
            report.impostor_scores.append(
                float(
                    cosine_similarity(
                        embed_samples(impostor, TARGET_SAMPLE_RATE), profile.embedding
                    )
                )
            )
    report.calibration = calibrate_threshold(report.genuine_scores, report.impostor_scores)
    return report


def format_verification_report(report: VerificationReport) -> str:
    """Render a verification report as Markdown."""
    lines = [
        "# Voice Cloning Studio — speaker verification report",
        "",
        report.headline(),
        "",
        "| pair | kind | similarity |",
        "| --- | --- | ---: |",
    ]
    for index, score in enumerate(report.genuine_scores):
        lines.append(f"| {index + 1} | genuine | {score:.3f} |")
    for index, score in enumerate(report.impostor_scores):
        lines.append(f"| {index + 1} | impostor | {score:.3f} |")
    lines.append("")
    if report.calibration:
        lines.append(
            "Recommended threshold: "
            f"{report.calibration.threshold:.3f} "
            f"(EER {report.calibration.eer:.1%})."
        )
    return "\n".join(lines) + "\n"


# --- Speaker identification --------------------------------------------


@dataclass
class IdentificationResult:
    """A clip ranked against every known voice: who is it, if anyone?"""

    ranked: list[tuple[str, float]]
    threshold: float

    @property
    def best(self) -> tuple[str, float] | None:
        """The closest voice and its similarity, or None when no voices."""
        return self.ranked[0] if self.ranked else None

    @property
    def identified(self) -> bool:
        """True when the closest voice clears the threshold."""
        return self.best is not None and self.best[1] >= self.threshold

    def describe(self) -> str:
        if not self.ranked:
            return "No known voices to identify against."
        lines = ["Closest voices:"]
        for name, similarity in self.ranked:
            lines.append(f"  {name}: {similarity:.3f}")
        if self.identified:
            name, similarity = self.best  # type: ignore[misc]
            lines.append(
                f"Identified as {name!r} (similarity {similarity:.3f} "
                f">= threshold {self.threshold:.2f})."
            )
        else:
            lines.append(f"No voice clears the {self.threshold:.2f} threshold — unknown speaker.")
        return "\n".join(lines)


def identify_samples(
    samples: np.ndarray,
    sample_rate: int,
    profiles: list[SpeakerProfile],
    threshold: float = DEFAULT_VERIFY_THRESHOLD,
    top_n: int = 3,
) -> IdentificationResult:
    """Rank ``profiles`` by similarity to raw audio.

    Verification asks "is this Alice?"; identification asks "who is
    this?" — the same embedding, scored against every known voice
    instead of one claimed one. Raises ``ValueError`` for empty
    audio, a threshold outside [0, 1], or a non-positive ``top_n``.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be in [0, 1], got {threshold}")
    if top_n < 1:
        raise ValueError(f"top_n must be at least 1, got {top_n}")
    if len(samples) == 0:
        raise ValueError("cannot identify empty audio")
    embedding = embed_samples(samples, sample_rate)
    ranked = sorted(
        (
            (profile.name, float(cosine_similarity(embedding, profile.embedding)))
            for profile in profiles
        ),
        key=lambda item: item[1],
        reverse=True,
    )
    return IdentificationResult(ranked=ranked[:top_n], threshold=threshold)


def identify_file(
    path: str,
    profiles: list[SpeakerProfile],
    threshold: float = DEFAULT_VERIFY_THRESHOLD,
    top_n: int = 3,
) -> IdentificationResult:
    """Rank ``profiles`` by similarity to a WAV file."""
    samples, sample_rate = load_wav(path)
    if sample_rate != TARGET_SAMPLE_RATE:
        samples = resample(samples, sample_rate, TARGET_SAMPLE_RATE)
    return identify_samples(samples, TARGET_SAMPLE_RATE, profiles, threshold, top_n)
