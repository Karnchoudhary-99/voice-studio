"""Prosody transfer: borrow the melody of one recording for a cloned voice.

A speaker profile says *who* is talking; a prosody contour says *how*
they said it — the pitch rises and falls and the loud and soft parts
of one source utterance. :func:`extract_prosody` measures that contour
from a recording (per-frame pitch as semitone offsets from the
source's median F0, and per-frame energy in dB from the median voiced
frame), :func:`apply_prosody` maps it onto a TTS segment plan by
relative position, and :func:`speak_with_prosody` speaks text in a
cloned voice with the borrowed delivery.

The transfer is deliberately relative, not absolute: the contour is
stored as offsets from the *source* speaker's median pitch, so it
applies to any target voice without dragging the target's pitch up or
down to the source's. Unvoiced frames (pauses, fricatives) are filled
by interpolating between the voiced frames around them, so the contour
is defined everywhere the text needs it.

Honest limits: only pitch and energy transfer — rhythm (segment
durations) is still the planner's own, so a fast source does not make
the output fast. The pitch track is the same autocorrelation tracker
used everywhere else in the studio, so a noisy or breathy source
gives a noisier contour; :func:`extract_prosody` refuses sources with
too little voiced speech rather than transferring garbage.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from voice_studio.audio import (
    TARGET_SAMPLE_RATE,
    frame_energy,
    frame_signal,
    peak_normalize,
    resample,
)
from voice_studio.clone import VoiceModel, adapt_speaker_spec, measure_voice
from voice_studio.embedding import cosine_similarity, embed_samples
from voice_studio.features import pitch_track
from voice_studio.style import StylePreset, parse_style
from voice_studio.synth import SPEAKER_A, SpeakerSpec
from voice_studio.tts import Segment, SpeakResult, normalize_text, plan_segments, render_segments

# Pitch is tracked on 50 ms frames: the 25 ms tracker used by analysis
# cannot see F0 below ~100 Hz (the Hann window kills the autocorrelation
# at a two-period lag) — the same lesson as measure_voice.
FRAME_MS = 50.0
HOP_MS = 10.0
MIN_DURATION_S = 0.5
MIN_VOICED_FRACTION = 0.2
# Offsets are clipped so one wild frame cannot push a segment to an
# absurd pitch or level: +/-12 semitones is an octave either way.
MAX_SEMITONE_OFFSET = 12.0
MAX_ENERGY_DB = 12.0
MIN_F0_FACTOR = 0.6
MAX_F0_FACTOR = 1.7
MIN_ENERGY_FACTOR = 0.5
MAX_ENERGY_FACTOR = 1.6


@dataclass(frozen=True)
class ProsodyContour:
    """Pitch + energy contour of a source utterance.

    ``semitones`` is the per-frame pitch offset from the source's
    median voiced F0, ``energy_db`` the per-frame energy in dB from
    the median voiced frame's energy. Unvoiced frames are filled by
    interpolation between their voiced neighbours, so both arrays are
    defined for every frame; ``voiced`` records which frames were
    actually measured.
    """

    semitones: np.ndarray
    energy_db: np.ndarray
    voiced: np.ndarray
    frame_hop_s: float
    duration_s: float
    source_median_f0: float
    voiced_fraction: float

    def describe(self) -> str:
        """One-line summary of the contour."""
        voiced_semitones = self.semitones[self.voiced]
        spread = (
            float(np.max(voiced_semitones) - np.min(voiced_semitones))
            if len(voiced_semitones)
            else 0.0
        )
        return (
            f"Prosody: median pitch {self.source_median_f0:.0f} Hz, "
            f"{self.voiced_fraction:.0%} voiced, "
            f"pitch range {spread:.1f} semitones over {self.duration_s:.1f}s"
        )


def _interpolate_unvoiced(values: np.ndarray, voiced: np.ndarray) -> np.ndarray:
    """Fill unvoiced frames by linear interpolation between voiced ones."""
    voiced_idx = np.flatnonzero(voiced)
    positions = np.arange(len(values), dtype=np.float64)
    return np.interp(positions, voiced_idx, values[voiced_idx])


def extract_prosody(
    samples: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> ProsodyContour:
    """Measure the pitch + energy contour of a source utterance.

    Raises ``ValueError`` for clips that are too short, silent, or
    have too little voiced speech to transfer anything from.
    """
    if sample_rate != TARGET_SAMPLE_RATE:
        samples = resample(np.asarray(samples, dtype=np.float32), sample_rate, TARGET_SAMPLE_RATE)
    samples = np.asarray(samples, dtype=np.float64)
    duration_s = len(samples) / TARGET_SAMPLE_RATE
    if duration_s < MIN_DURATION_S:
        raise ValueError(
            f"prosody source is too short ({duration_s:.2f}s, need {MIN_DURATION_S}s)"
        )
    frames = frame_signal(samples, TARGET_SAMPLE_RATE, frame_ms=FRAME_MS, hop_ms=HOP_MS)
    if len(frames) == 0:
        raise ValueError("prosody source has no analysable frames")
    f0s = pitch_track(frames, TARGET_SAMPLE_RATE)
    energies = frame_energy(frames)
    voiced = f0s > 0
    voiced_fraction = float(np.mean(voiced))
    if voiced_fraction < MIN_VOICED_FRACTION:
        raise ValueError(
            f"prosody source has too little voiced speech "
            f"({voiced_fraction:.0%} voiced, need {MIN_VOICED_FRACTION:.0%})"
        )
    median_f0 = float(np.median(f0s[voiced]))
    semitones = np.where(
        voiced, 12.0 * np.log2(np.maximum(f0s, 1e-6) / median_f0), 0.0
    )
    semitones = np.clip(_interpolate_unvoiced(semitones, voiced), -MAX_SEMITONE_OFFSET, MAX_SEMITONE_OFFSET)
    median_energy = float(np.median(energies[voiced]))
    energy_db = 10.0 * np.log10(np.maximum(energies, 1e-12) / max(median_energy, 1e-12))
    energy_db = np.clip(_interpolate_unvoiced(energy_db, voiced), -MAX_ENERGY_DB, MAX_ENERGY_DB)
    return ProsodyContour(
        semitones=semitones,
        energy_db=energy_db,
        voiced=voiced,
        frame_hop_s=HOP_MS / 1000.0,
        duration_s=duration_s,
        source_median_f0=median_f0,
        voiced_fraction=voiced_fraction,
    )


def sample_contour(contour: ProsodyContour, position: float) -> tuple[float, float]:
    """Pitch offset (semitones) and energy factor at a position in [0, 1].

    The position is relative — 0.0 is the start of the source, 1.0
    the end — so a contour transfers onto text of any length.
    """
    position = float(np.clip(position, 0.0, 1.0))
    n_frames = len(contour.semitones)
    at = position * (n_frames - 1)
    indices = np.arange(n_frames, dtype=np.float64)
    semitone = float(np.interp(at, indices, contour.semitones))
    energy_db = float(np.interp(at, indices, contour.energy_db))
    return semitone, 10.0 ** (energy_db / 20.0)


def apply_prosody(segments: list[Segment], contour: ProsodyContour) -> list[Segment]:
    """Map a prosody contour onto a TTS segment plan.

    Each sounded segment takes the contour's pitch offset and energy
    at its midpoint (relative position in the plan); pauses are left
    alone, and the applied factors are clipped so one extreme frame
    cannot wreck a segment.
    """
    total = sum(segment.duration_s for segment in segments)
    if total <= 0:
        raise ValueError("cannot apply prosody to an empty segment plan")
    applied: list[Segment] = []
    elapsed = 0.0
    for segment in segments:
        midpoint = (elapsed + segment.duration_s / 2.0) / total
        elapsed += segment.duration_s
        if segment.kind == "pause":
            applied.append(segment)
            continue
        semitone, energy = sample_contour(contour, midpoint)
        f0_factor = float(
            np.clip(segment.f0_factor * 2.0 ** (semitone / 12.0), MIN_F0_FACTOR, MAX_F0_FACTOR)
        )
        energy = float(np.clip(energy, MIN_ENERGY_FACTOR, MAX_ENERGY_FACTOR))
        applied.append(replace(segment, f0_factor=f0_factor, energy=energy))
    return applied


def speak_with_prosody(
    text: str,
    model: VoiceModel,
    source_samples: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
    seed: int = 0,
    base_spec: SpeakerSpec = SPEAKER_A,
    style: StylePreset | str | None = None,
) -> SpeakResult:
    """Speak ``text`` in ``model``'s voice with a source recording's delivery.

    The source recording supplies the prosody contour (see
    :func:`extract_prosody`); the cloned voice supplies the pitch and
    timbre. A speaking style may still be given — it reshapes the plan
    first, and the contour is applied on top of it.
    """
    normalised = normalize_text(text)
    style = parse_style(style)
    contour = extract_prosody(source_samples, sample_rate)
    adapted = adapt_speaker_spec(base_spec, model, seed=seed, sample_rate=TARGET_SAMPLE_RATE)
    segments = apply_prosody(plan_segments(normalised, adapted, style=style), contour)
    pitch_shift = 2.0 ** (style.pitch_shift_semitones / 12.0)
    samples = render_segments(segments, adapted, seed, TARGET_SAMPLE_RATE, pitch_shift)
    peak = min(0.99, 0.9 * style.energy)
    samples = peak_normalize(samples, peak=peak)
    mean_f0, _ = measure_voice(samples, TARGET_SAMPLE_RATE)
    similarity = float(cosine_similarity(embed_samples(samples, TARGET_SAMPLE_RATE), model.embedding))
    return SpeakResult(
        samples=samples,
        sample_rate=TARGET_SAMPLE_RATE,
        text=normalised,
        duration_s=len(samples) / TARGET_SAMPLE_RATE,
        n_words=len(normalised.split()),
        mean_f0=mean_f0,
        similarity=similarity,
        adapted_spec=adapted,
        style=style.name,
    )
