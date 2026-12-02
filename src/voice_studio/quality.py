"""Reference recording quality assessment.

A clone is only as good as its reference: a clipped, noisy, or
half-silent recording bakes those flaws into the speaker profile.
``assess_reference`` measures a clip before it is analysed and
returns a verdict (``excellent`` / ``good`` / ``usable`` / ``poor``)
with the concrete issues behind it, so a bad recording is caught
at record time instead of blamed on the cloning later.

The measurements are deliberately plain: duration and voiced
fraction (frame-energy gating, the same rule ``trim_silence`` uses),
level and clipping, an SNR estimate from the quietest frames, and
pitch stability in semitones over voiced frames. Two VAD readings
round it out — how many speech segments the clip holds and how long
its longest pause runs — so a recording that is one long take reads
differently from one stitched out of fragments. Nothing here needs
a model — it runs on the same numpy-only stack as the rest of the
studio.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from voice_studio.audio import (
    TARGET_SAMPLE_RATE,
    frame_energy,
    frame_signal,
    load_wav,
    resample,
)
from voice_studio.features import pitch_track
from voice_studio.vad import detect_speech, longest_pause

MIN_USABLE_SPEECH_S = 1.0
RECOMMENDED_SPEECH_S = 3.0
VOICED_THRESHOLD_DB = -40.0
CLIPPING_LEVEL = 0.999

VERDICTS = ("excellent", "good", "usable", "poor")


@dataclass
class ReferenceQuality:
    """Measured quality of one reference recording."""

    duration_s: float
    voiced_duration_s: float
    voiced_fraction: float
    rms: float
    peak: float
    clipping_fraction: float
    snr_db: float | None
    pitch_spread_semitones: float | None
    verdict: str
    speech_segments: int = 0
    longest_pause_s: float = 0.0
    issues: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "duration_s": round(self.duration_s, 3),
            "voiced_duration_s": round(self.voiced_duration_s, 3),
            "voiced_fraction": round(self.voiced_fraction, 3),
            "rms": round(self.rms, 4),
            "peak": round(self.peak, 4),
            "clipping_fraction": round(self.clipping_fraction, 4),
            "snr_db": None if self.snr_db is None else round(self.snr_db, 1),
            "pitch_spread_semitones": (
                None
                if self.pitch_spread_semitones is None
                else round(self.pitch_spread_semitones, 2)
            ),
            "verdict": self.verdict,
            "speech_segments": self.speech_segments,
            "longest_pause_s": round(self.longest_pause_s, 3),
            "issues": list(self.issues),
            "recommendations": list(self.recommendations),
        }

    def describe(self) -> str:
        """One-line human-readable summary, e.g. ``good (SNR 21 dB)``."""
        parts = [self.verdict]
        if self.snr_db is not None:
            parts.append(f"SNR {self.snr_db:.0f} dB")
        parts.append(f"{self.voiced_duration_s:.1f}s of speech")
        if self.clipping_fraction > 0:
            parts.append(f"{self.clipping_fraction:.1%} clipped")
        summary = ", ".join(parts)
        if self.issues:
            summary += " — " + "; ".join(self.issues)
        return summary


def _snr_db(energies: np.ndarray, voiced: np.ndarray) -> float | None:
    """Speech-vs-noise estimate: voiced-frame energy over quiet-decile energy.

    Returns ``None`` when there is no measurable noise floor (a
    noiseless synthetic clip) or no voiced frames to compare against.
    """
    if len(energies) == 0 or not voiced.any():
        return None
    speech_energy = float(np.mean(energies[voiced]))
    n_noise = max(1, len(energies) // 10)
    quiet_idx = np.argsort(energies)[:n_noise]
    noise_energy = float(np.mean(energies[quiet_idx]))
    if noise_energy <= 0.0 or speech_energy <= 0.0:
        return None
    return 10.0 * math.log10(speech_energy / noise_energy)


def _pitch_spread(frames: np.ndarray, sample_rate: int, voiced: np.ndarray) -> float | None:
    """Std-dev of voiced pitch in semitones around the median pitch.

    Returns ``None`` when fewer than five voiced frames carry a
    pitch — a whisper, a monotone buzz, or pure noise has no stable
    pitch to measure.
    """
    if len(frames) == 0 or not voiced.any():
        return None
    f0s = pitch_track(frames, sample_rate)
    voiced_f0 = f0s[voiced & (f0s > 0)]
    if len(voiced_f0) < 5:
        return None
    median_f0 = float(np.median(voiced_f0))
    if median_f0 <= 0:
        return None
    semitones = 12.0 * np.log2(voiced_f0.astype(np.float64) / median_f0)
    return float(np.std(semitones))


def assess_reference(
    samples: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE
) -> ReferenceQuality:
    """Score a reference recording and explain the score.

    Starts at 100 and subtracts a penalty per flaw, so the verdict
    reflects the *combination* of problems — a short, quiet clip is
    worse than a short one alone. The bars are calibrated on the
    studio's synthetic voices (a clean 3 s clip scores ``excellent``)
    and on deliberately degraded copies of them.
    """
    samples = np.asarray(samples, dtype=np.float32)
    duration_s = len(samples) / sample_rate if sample_rate else 0.0
    if len(samples) == 0:
        return ReferenceQuality(
            duration_s=0.0,
            voiced_duration_s=0.0,
            voiced_fraction=0.0,
            rms=0.0,
            peak=0.0,
            clipping_fraction=0.0,
            snr_db=None,
            pitch_spread_semitones=None,
            verdict="poor",
            speech_segments=0,
            longest_pause_s=0.0,
            issues=["recording is empty"],
            recommendations=["record at least 3 seconds of clear speech"],
        )

    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
    peak = float(np.max(np.abs(samples)))
    clipping_fraction = float(np.mean(np.abs(samples) >= CLIPPING_LEVEL))

    frames = frame_signal(samples, sample_rate)
    hop_s = 0.010
    frame_s = 0.025
    segments = detect_speech(samples, sample_rate)
    pause_s = longest_pause(samples, sample_rate)
    if len(frames):
        energies = frame_energy(frames)
        peak_energy = float(np.max(energies))
        if peak_energy == 0.0:
            # Pure silence: every frame is ">= 0", so gate explicitly.
            voiced = np.zeros(len(frames), dtype=bool)
        else:
            threshold = peak_energy * 10.0 ** (VOICED_THRESHOLD_DB / 10.0)
            voiced = energies >= threshold
        voiced_fraction = float(np.mean(voiced))
        # Frames tile the clip at the hop, plus one frame length for
        # the last frame's own width — otherwise a 3.0 s clip of
        # continuous speech measures as 2.98 s and trips the
        # "short reference" bar by a rounding error.
        voiced_duration_s = float(np.sum(voiced)) * hop_s + (frame_s if voiced.any() else 0.0)
        snr = _snr_db(energies, voiced)
        spread = _pitch_spread(frames, sample_rate, voiced)
    else:
        voiced_fraction = 0.0
        voiced_duration_s = 0.0
        snr = None
        spread = None

    score = 100.0
    issues: list[str] = []
    recommendations: list[str] = []

    def penalise(points: float, issue: str, recommendation: str) -> None:
        nonlocal score
        score -= points
        issues.append(issue)
        recommendations.append(recommendation)

    if voiced_duration_s < MIN_USABLE_SPEECH_S:
        penalise(
            60.0,
            f"only {voiced_duration_s:.1f}s of usable speech (minimum {MIN_USABLE_SPEECH_S:.0f}s)",
            "record a longer reference — at least 3 seconds of clear speech",
        )
    elif voiced_duration_s < RECOMMENDED_SPEECH_S:
        penalise(
            15.0,
            f"short reference ({voiced_duration_s:.1f}s of speech)",
            "record at least 3 seconds — longer references make steadier profiles",
        )

    if voiced_fraction < 0.3:
        penalise(
            40.0,
            f"only {voiced_fraction:.0%} of the clip is speech",
            "trim long pauses and silence from the recording",
        )
    elif voiced_fraction < 0.5:
        penalise(
            15.0,
            f"much of the clip is silence ({voiced_fraction:.0%} speech)",
            "trim leading and trailing silence from the recording",
        )

    if clipping_fraction > 0.05:
        penalise(
            40.0,
            f"{clipping_fraction:.1%} of samples are clipped",
            "re-record at a lower level — clipping cannot be repaired afterwards",
        )
    elif clipping_fraction > 0.005:
        penalise(
            20.0,
            f"{clipping_fraction:.1%} of samples are clipped",
            "lower the recording level slightly to avoid clipping",
        )
    elif clipping_fraction > 0.0005:
        # A handful of clipped samples (fewer than ~1 in 2000) is
        # inaudible and not worth flagging — below this the count is
        # usually a single peak hitting full scale, not real clipping.
        penalise(
            5.0,
            f"a few samples clip ({clipping_fraction:.2%})",
            "keep peaks below full scale when recording",
        )

    if snr is not None:
        if snr < 6.0:
            penalise(
                30.0,
                f"very noisy (SNR {snr:.0f} dB)",
                "record in a quieter room, or analyse with --denoise",
            )
        elif snr < 12.0:
            penalise(
                15.0,
                f"noticeable background noise (SNR {snr:.0f} dB)",
                "record in a quieter room, or analyse with --denoise",
            )
        elif snr < 20.0:
            penalise(5.0, f"some background noise (SNR {snr:.0f} dB)", "a quieter room helps")

    if spread is None:
        if voiced_duration_s >= MIN_USABLE_SPEECH_S:
            penalise(
                10.0,
                "no stable pitch detected in the speech",
                "speak clearly at a natural pitch — whispers and monotone reads clone badly",
            )
    elif spread > 4.0:
        penalise(
            15.0,
            f"pitch wanders ±{spread:.1f} semitones",
            "keep a steadier speaking voice for the reference",
        )
    elif spread > 2.5:
        penalise(5.0, f"pitch varies ±{spread:.1f} semitones", "a steadier read helps")

    if 0.0 < rms < 0.005:
        penalise(
            15.0,
            f"very quiet recording (RMS {rms:.4f})",
            "record closer to the microphone or raise the input level",
        )
    elif rms == 0.0:
        penalise(60.0, "recording is silent", "record at least 3 seconds of clear speech")

    if score >= 90.0:
        verdict = "excellent"
    elif score >= 75.0:
        verdict = "good"
    elif score >= 50.0:
        verdict = "usable"
    else:
        verdict = "poor"

    return ReferenceQuality(
        duration_s=duration_s,
        voiced_duration_s=voiced_duration_s,
        voiced_fraction=voiced_fraction,
        rms=rms,
        peak=peak,
        clipping_fraction=clipping_fraction,
        snr_db=snr,
        pitch_spread_semitones=spread,
        verdict=verdict,
        speech_segments=len(segments),
        longest_pause_s=pause_s,
        issues=issues,
        recommendations=recommendations,
    )


def assess_file(path: str, target_sample_rate: int = TARGET_SAMPLE_RATE) -> ReferenceQuality:
    """Assess a WAV file on disk, resampling to the studio rate first."""
    samples, sample_rate = load_wav(path)
    if sample_rate != target_sample_rate:
        samples = resample(samples, sample_rate, target_sample_rate)
    return assess_reference(samples, target_sample_rate)
