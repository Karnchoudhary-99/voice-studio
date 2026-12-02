"""Voice activity detection: find the speech segments in a recording.

``trim_silence`` (in :mod:`voice_studio.audio`) only trims the edges of a
clip, with a threshold relative to the loudest frame — it cannot tell
a talker who pauses mid-sentence from one long utterance, and on a
noisy recording the peak-relative threshold lets the noise floor
through as "speech". This module does the fuller job: frame energies
against an *adaptive* noise floor estimated from the clip's own
quietest frames, a hangover that bridges the short pauses inside an
utterance, and a minimum-duration filter that drops isolated blips.

The output is a list of time-stamped speech segments, so callers can
report where the speech is (``voice-studio vad``), measure how much
of a reference is actually usable (the quality report), or keep only
the speech (``--extract``) before cloning from a rambling recording.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from voice_studio.audio import TARGET_SAMPLE_RATE, frame_energy, frame_signal

FRAME_MS = 25.0
HOP_MS = 10.0
DEFAULT_THRESHOLD_DB = 8.0
DEFAULT_HANGOVER_MS = 250.0
DEFAULT_MIN_SPEECH_MS = 120.0


@dataclass
class SpeechSegment:
    """One continuous stretch of speech, in seconds."""

    start_s: float
    end_s: float

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s

    def to_dict(self) -> dict:
        return {
            "start_s": round(self.start_s, 3),
            "end_s": round(self.end_s, 3),
            "duration_s": round(self.duration_s, 3),
        }


def _voiced_mask(
    samples: np.ndarray,
    sample_rate: int,
    threshold_db: float,
) -> tuple[np.ndarray, float, float]:
    """Frame-level speech mask from an adaptive noise-floor threshold.

    Returns ``(voiced, hop_s, frame_s)``. The noise floor is the mean
    energy of the quietest decile of frames; the threshold sits
    ``threshold_db`` above it, and never below -40 dB under the
    loudest frame (the same rule ``trim_silence`` uses) — on a clean
    clip of continuous speech the quietest decile is itself speech,
    so the floor rule is capped at -6 dB under the peak to keep it
    from eating the quieter syllables.
    """
    frames = frame_signal(samples, sample_rate, frame_ms=FRAME_MS, hop_ms=HOP_MS)
    hop_s = HOP_MS / 1000.0
    frame_s = FRAME_MS / 1000.0
    if len(frames) == 0:
        return np.empty(0, dtype=bool), hop_s, frame_s
    energies = frame_energy(frames)
    peak_energy = float(np.max(energies))
    if peak_energy == 0.0:
        return np.zeros(len(frames), dtype=bool), hop_s, frame_s
    n_noise = max(1, len(frames) // 10)
    quiet_idx = np.argsort(energies)[:n_noise]
    noise_floor = float(np.mean(energies[quiet_idx]))
    floor_threshold = noise_floor * 10.0 ** (threshold_db / 10.0)
    peak_threshold = peak_energy * 10.0 ** (-40.0 / 10.0)
    # The floor rule is the operative one on noisy clips, the peak
    # rule on clean ones — so the threshold is the *higher* of the
    # two. (An earlier version took the lower one: on a clip whose
    # silence is exactly zero the floor is 0, the threshold collapsed
    # to 0, and every frame counted as speech.) The floor rule is
    # capped at -6 dB below the peak so a constant-energy signal
    # (a pure tone, no quiet frames at all) is still detected rather
    # than priced out by its own floor estimate.
    floor_threshold = min(floor_threshold, peak_energy * 10.0 ** (-6.0 / 10.0))
    threshold = max(floor_threshold, peak_threshold)
    return energies >= threshold, hop_s, frame_s


def _merge_runs(runs: list[tuple[int, int]], max_gap_frames: int) -> list[tuple[int, int]]:
    """Merge runs separated by a gap of at most ``max_gap_frames``.

    This is the hangover: short pauses inside an utterance are
    bridged, but the outer edges of the merged run stay where the
    speech actually starts and ends — unlike dilation, which would
    also push both edges out by the full hangover.
    """
    merged: list[tuple[int, int]] = []
    for first, last in runs:
        if merged and first - merged[-1][1] - 1 <= max_gap_frames:
            merged[-1] = (merged[-1][0], last)
        else:
            merged.append((first, last))
    return merged


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Inclusive (first, last) frame index of each ``True`` run."""
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for i, value in enumerate(mask):
        if value and start is None:
            start = i
        elif not value and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(mask) - 1))
    return runs


def detect_speech(
    samples: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
    threshold_db: float = DEFAULT_THRESHOLD_DB,
    hangover_ms: float = DEFAULT_HANGOVER_MS,
    min_speech_ms: float = DEFAULT_MIN_SPEECH_MS,
) -> list[SpeechSegment]:
    """Detect the speech segments of a recording.

    ``threshold_db`` is how far above the clip's own noise floor a
    frame must be to count as speech (default 8 dB). ``hangover_ms``
    bridges pauses shorter than that inside an utterance, so "hello
    [pause] world" is one segment, not two. Segments shorter than
    ``min_speech_ms`` are dropped as blips — a door slam, a mic tap.
    """
    samples = np.asarray(samples, dtype=np.float32)
    if len(samples) == 0 or sample_rate <= 0:
        return []
    voiced, hop_s, frame_s = _voiced_mask(samples, sample_rate, threshold_db)
    if len(voiced) == 0 or not voiced.any():
        return []
    hangover_frames = max(0, round(hangover_ms / HOP_MS))
    runs = _merge_runs(_runs(voiced), hangover_frames)
    min_frames = max(1, round(min_speech_ms / HOP_MS))
    segments: list[SpeechSegment] = []
    for first, last in runs:
        if last - first + 1 < min_frames:
            continue
        segments.append(SpeechSegment(start_s=first * hop_s, end_s=last * hop_s + frame_s))
    return segments


def speech_ratio(
    samples: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
    **kwargs: float,
) -> float:
    """Fraction of the clip that is speech (0.0 for silence)."""
    samples = np.asarray(samples, dtype=np.float32)
    if len(samples) == 0 or sample_rate <= 0:
        return 0.0
    total = sum(segment.duration_s for segment in detect_speech(samples, sample_rate, **kwargs))
    return min(1.0, total / (len(samples) / sample_rate))


def longest_pause(
    samples: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
    **kwargs: float,
) -> float:
    """Longest silence stretch in the clip, in seconds.

    Leading silence, trailing silence, and the gaps between speech
    segments all count; a clip with no speech at all pauses for its
    whole duration.
    """
    samples = np.asarray(samples, dtype=np.float32)
    duration_s = len(samples) / sample_rate if sample_rate else 0.0
    if len(samples) == 0:
        return 0.0
    segments = detect_speech(samples, sample_rate, **kwargs)
    if not segments:
        return duration_s
    pauses = [segments[0].start_s]
    for prev, next_ in itertools.pairwise(segments):
        pauses.append(next_.start_s - prev.end_s)
    pauses.append(duration_s - segments[-1].end_s)
    return max(0.0, max(pauses))


def extract_speech(
    samples: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
    pad_ms: float = 50.0,
    **kwargs: float,
) -> np.ndarray:
    """Keep only the speech: concatenate the detected segments.

    Each segment keeps ``pad_ms`` of context on both sides so onsets
    and offsets are not clipped. A clip with no detected speech
    returns an empty array.
    """
    samples = np.asarray(samples, dtype=np.float32)
    if len(samples) == 0:
        return samples.copy()
    segments = detect_speech(samples, sample_rate, **kwargs)
    if not segments:
        return np.empty(0, dtype=np.float32)
    pad = max(0, round(sample_rate * pad_ms / 1000.0))
    parts: list[np.ndarray] = []
    for segment in segments:
        start = max(0, round(segment.start_s * sample_rate) - pad)
        end = min(len(samples), round(segment.end_s * sample_rate) + pad)
        if end > start:
            parts.append(samples[start:end])
    if not parts:
        return np.empty(0, dtype=np.float32)
    return np.concatenate(parts).astype(np.float32)
