"""Tests for voice activity detection (vad.py)."""

import numpy as np
import pytest

from voice_studio.synth import SPEAKER_A, synthesize_utterance
from voice_studio.vad import (
    SpeechSegment,
    detect_speech,
    extract_speech,
    longest_pause,
    speech_ratio,
)

SAMPLE_RATE = 16000


def _speech(duration_s: float, seed: int = 1) -> np.ndarray:
    return synthesize_utterance(
        SPEAKER_A, duration_s=duration_s, seed=seed, sample_rate=SAMPLE_RATE
    )


def _silence(duration_s: float) -> np.ndarray:
    return np.zeros(int(duration_s * SAMPLE_RATE), dtype=np.float32)


def _join(*parts: np.ndarray) -> np.ndarray:
    return np.concatenate(parts).astype(np.float32)


def test_clean_utterance_is_one_segment():
    clip = _speech(3.0)
    segments = detect_speech(clip, SAMPLE_RATE)
    assert len(segments) == 1
    assert segments[0].start_s == pytest.approx(0.0, abs=0.15)
    assert segments[0].end_s == pytest.approx(3.0, abs=0.15)
    assert segments[0].duration_s == pytest.approx(3.0, abs=0.2)


def test_leading_and_trailing_silence_trimmed_from_segment():
    clip = _join(_silence(1.0), _speech(2.0), _silence(1.0))
    segments = detect_speech(clip, SAMPLE_RATE)
    assert len(segments) == 1
    assert segments[0].start_s == pytest.approx(1.0, abs=0.15)
    assert segments[0].end_s == pytest.approx(3.0, abs=0.15)


def test_long_pause_splits_into_two_segments():
    clip = _join(_speech(1.5, seed=1), _silence(0.6), _speech(1.5, seed=2))
    segments = detect_speech(clip, SAMPLE_RATE)
    assert len(segments) == 2
    assert segments[0].end_s < 1.7
    assert segments[1].start_s == pytest.approx(2.1, abs=0.15)
    assert segments[1].end_s == pytest.approx(3.6, abs=0.15)


def test_short_pause_is_bridged_by_hangover():
    clip = _join(_speech(1.5, seed=1), _silence(0.15), _speech(1.5, seed=2))
    segments = detect_speech(clip, SAMPLE_RATE)
    assert len(segments) == 1
    assert segments[0].duration_s == pytest.approx(3.15, abs=0.2)


def test_small_hangover_does_not_bridge_the_gap():
    # A 150 ms gap with a 50 ms hangover: no single segment may span
    # the middle of the gap (1.575 s). The utterances themselves may
    # fragment on their own syllable pauses — only the gap matters.
    clip = _join(_speech(1.5, seed=1), _silence(0.15), _speech(1.5, seed=2))
    segments = detect_speech(clip, SAMPLE_RATE, hangover_ms=50.0)
    assert len(segments) >= 2
    assert not any(s.start_s < 1.575 < s.end_s for s in segments)
    assert segments[-1].end_s == pytest.approx(3.15, abs=0.15)


def test_pure_silence_has_no_segments():
    assert detect_speech(_silence(3.0), SAMPLE_RATE) == []
    assert detect_speech(np.zeros(0, dtype=np.float32), SAMPLE_RATE) == []
    assert speech_ratio(_silence(3.0), SAMPLE_RATE) == 0.0
    assert longest_pause(_silence(3.0), SAMPLE_RATE) == pytest.approx(3.0)
    assert len(extract_speech(_silence(3.0), SAMPLE_RATE)) == 0


def test_short_blip_is_dropped_by_min_speech():
    blip = _speech(0.05, seed=3)
    assert detect_speech(blip, SAMPLE_RATE) == []
    assert detect_speech(blip, SAMPLE_RATE, min_speech_ms=0.0) != []


def test_speech_ratio_measures_speech_share():
    clip = _join(_silence(1.0), _speech(2.0), _silence(1.0))
    assert speech_ratio(clip, SAMPLE_RATE) == pytest.approx(0.5, abs=0.05)
    assert speech_ratio(_speech(3.0), SAMPLE_RATE) == pytest.approx(1.0, abs=0.05)


def test_longest_pause_counts_leading_and_inner_gaps():
    clip = _join(_silence(1.0), _speech(1.0, seed=1), _silence(0.6), _speech(1.0, seed=2))
    assert longest_pause(clip, SAMPLE_RATE) == pytest.approx(1.0, abs=0.15)
    assert longest_pause(_speech(3.0), SAMPLE_RATE) == pytest.approx(0.0, abs=0.15)


def test_noisy_speech_still_detected_and_silence_still_silent():
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.02, 16000 * 5).astype(np.float32)
    speech = _speech(2.0, seed=1)
    clip = noise.copy()
    clip[16000:48000] += speech
    segments = detect_speech(clip, SAMPLE_RATE)
    assert len(segments) == 1
    assert segments[0].start_s == pytest.approx(1.0, abs=0.2)
    assert segments[0].end_s == pytest.approx(3.0, abs=0.2)


def test_extract_speech_keeps_only_speech():
    clip = _join(_silence(1.0), _speech(2.0, seed=1), _silence(0.5), _speech(1.0, seed=2))
    extracted = extract_speech(clip, SAMPLE_RATE)
    # Two utterances (2.0 s + 1.0 s) plus 50 ms padding per segment edge.
    assert len(extracted) / SAMPLE_RATE == pytest.approx(3.2, abs=0.15)
    assert speech_ratio(extracted, SAMPLE_RATE) == pytest.approx(1.0, abs=0.05)


def test_extract_speech_no_pad_matches_segments():
    clip = _join(_silence(1.0), _speech(2.0, seed=1), _silence(1.0))
    segments = detect_speech(clip, SAMPLE_RATE)
    extracted = extract_speech(clip, SAMPLE_RATE, pad_ms=0.0)
    expected = sum(s.duration_s for s in segments)
    assert len(extracted) / SAMPLE_RATE == pytest.approx(expected, abs=0.05)


def test_segment_to_dict_rounds_to_ms():
    segment = SpeechSegment(start_s=1.23456, end_s=2.34567)
    assert segment.to_dict() == {"start_s": 1.235, "end_s": 2.346, "duration_s": 1.111}
    assert segment.duration_s == pytest.approx(1.11111)


def test_threshold_knob_changes_sensitivity():
    # A very quiet utterance (x0.02) sits far below the noise floor's
    # threshold at a high bar, but is still found at a low one.
    quiet = _speech(2.0, seed=1) * 0.02
    strict = detect_speech(quiet, SAMPLE_RATE, threshold_db=20.0)
    loose = detect_speech(quiet, SAMPLE_RATE, threshold_db=3.0)
    assert len(loose) == 1
    assert len(strict) <= len(loose)
