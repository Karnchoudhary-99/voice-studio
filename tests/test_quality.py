"""Tests for reference recording quality assessment."""

import numpy as np
import pytest

from voice_studio.audio import write_wav
from voice_studio.quality import assess_file, assess_reference
from voice_studio.synth import SPEAKER_A, SPEAKER_B, synthesize_utterance

SAMPLE_RATE = 16000


@pytest.fixture
def clean():
    return synthesize_utterance(SPEAKER_A, duration_s=3.0, seed=1, sample_rate=SAMPLE_RATE)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def test_clean_clip_is_excellent(clean):
    quality = assess_reference(clean, SAMPLE_RATE)
    assert quality.verdict == "excellent"
    assert quality.issues == []
    assert quality.voiced_duration_s == pytest.approx(3.0, abs=0.05)
    assert quality.voiced_fraction == pytest.approx(1.0, abs=0.05)
    assert quality.clipping_fraction == 0.0
    assert quality.snr_db is not None and quality.snr_db > 20.0
    assert quality.pitch_spread_semitones is not None
    assert quality.pitch_spread_semitones < 2.5


def test_short_clip_is_poor(clean):
    quality = assess_reference(clean[:8000], SAMPLE_RATE)
    assert quality.verdict == "poor"
    assert any("usable speech" in issue for issue in quality.issues)
    assert any("longer reference" in rec for rec in quality.recommendations)


def test_noisy_clip_scores_worse_than_clean(clean, rng):
    noisy = clean + rng.normal(0, 0.05, len(clean)).astype(np.float32)
    quality = assess_reference(noisy, SAMPLE_RATE)
    assert quality.verdict in ("usable", "good")
    assert quality.snr_db is not None and quality.snr_db < 12.0
    assert any("noise" in issue for issue in quality.issues)


def test_clipped_clip_is_flagged(clean):
    clipped = np.clip(clean * 3.0, -1.0, 1.0)
    quality = assess_reference(clipped, SAMPLE_RATE)
    assert quality.clipping_fraction > 0.03
    assert quality.verdict != "excellent"
    assert any("clipped" in issue for issue in quality.issues)
    assert any("lower" in rec for rec in quality.recommendations)


def test_quiet_clip_is_flagged(clean):
    quality = assess_reference(clean * 0.02, SAMPLE_RATE)
    assert quality.rms < 0.005
    assert any("quiet" in issue for issue in quality.issues)


def test_silence_is_poor():
    quality = assess_reference(np.zeros(48000, dtype=np.float32), SAMPLE_RATE)
    assert quality.verdict == "poor"
    assert quality.voiced_duration_s == 0.0
    assert quality.voiced_fraction == 0.0
    assert quality.rms == 0.0
    assert quality.snr_db is None
    assert quality.pitch_spread_semitones is None


def test_empty_clip_is_poor():
    quality = assess_reference(np.zeros(0, dtype=np.float32), SAMPLE_RATE)
    assert quality.verdict == "poor"
    assert quality.duration_s == 0.0
    assert quality.issues == ["recording is empty"]


def test_silence_heavy_clip_reports_low_voiced_fraction(clean):
    padded = np.concatenate(
        [np.zeros(32000, dtype=np.float32), clean, np.zeros(32000, dtype=np.float32)]
    )
    quality = assess_reference(padded, SAMPLE_RATE)
    assert quality.voiced_fraction < 0.5
    assert any("silence" in issue for issue in quality.issues)


def test_other_speaker_also_scores_clean():
    other = synthesize_utterance(SPEAKER_B, duration_s=4.0, seed=2, sample_rate=SAMPLE_RATE)
    quality = assess_reference(other, SAMPLE_RATE)
    assert quality.verdict in ("excellent", "good")


def test_to_dict_round_trip(clean):
    quality = assess_reference(clean, SAMPLE_RATE)
    data = quality.to_dict()
    assert data["verdict"] == "excellent"
    assert data["duration_s"] == pytest.approx(3.0, abs=0.01)
    assert data["issues"] == []
    assert data["recommendations"] == []
    assert set(data) == {
        "duration_s",
        "voiced_duration_s",
        "voiced_fraction",
        "rms",
        "peak",
        "clipping_fraction",
        "snr_db",
        "pitch_spread_semitones",
        "verdict",
        "speech_segments",
        "longest_pause_s",
        "issues",
        "recommendations",
    }


def test_clean_clip_is_one_speech_segment(clean):
    quality = assess_reference(clean, SAMPLE_RATE)
    assert quality.speech_segments == 1
    assert quality.longest_pause_s == pytest.approx(0.0, abs=0.15)


def test_fragmented_clip_reports_segments_and_longest_pause(clean):
    fragmented = np.concatenate(
        [
            np.zeros(16000, dtype=np.float32),
            clean[:16000],
            np.zeros(9600, dtype=np.float32),
            clean[16000:],
            np.zeros(16000, dtype=np.float32),
        ]
    )
    quality = assess_reference(fragmented, SAMPLE_RATE)
    assert quality.speech_segments == 2
    assert quality.longest_pause_s == pytest.approx(1.0, abs=0.15)


def test_silence_reports_zero_segments_and_full_pause():
    quality = assess_reference(np.zeros(48000, dtype=np.float32), SAMPLE_RATE)
    assert quality.speech_segments == 0
    assert quality.longest_pause_s == pytest.approx(3.0)
    assert quality.verdict == "poor"


def test_describe_contains_verdict_and_measurements(clean):
    summary = assess_reference(clean, SAMPLE_RATE).describe()
    assert summary.startswith("excellent")
    assert "3.0s of speech" in summary
    noisy = clean + np.random.default_rng(1).normal(0, 0.05, len(clean)).astype(np.float32)
    assert "noise" in assess_reference(noisy, SAMPLE_RATE).describe()


def test_assess_file_reads_wav(tmp_path, clean):
    path = tmp_path / "ref.wav"
    write_wav(str(path), clean, SAMPLE_RATE)
    quality = assess_file(str(path))
    assert quality.verdict == "excellent"
    assert quality.duration_s == pytest.approx(3.0, abs=0.01)
