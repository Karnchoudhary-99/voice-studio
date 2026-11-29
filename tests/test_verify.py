"""Tests for speaker verification: decisions, error rates, calibration."""

from __future__ import annotations

import numpy as np
import pytest

from voice_studio.analyze import analyze_reference
from voice_studio.audio import TARGET_SAMPLE_RATE, write_wav
from voice_studio.synth import SPEAKER_A, SPEAKER_B, synthesize_utterance
from voice_studio.verify import (
    DEFAULT_VERIFY_THRESHOLD,
    calibrate_threshold,
    evaluate_verification,
    false_accept_rate,
    false_reject_rate,
    format_verification_report,
    identify_file,
    identify_samples,
    verify_file,
    verify_samples,
)


def _profile_for(spec, name: str, seed: int = 0):
    samples = synthesize_utterance(spec, duration_s=3.0, seed=seed, sample_rate=TARGET_SAMPLE_RATE)
    path = f"/tmp/voice-studio-test-verify-{name}.wav"
    write_wav(path, samples, TARGET_SAMPLE_RATE)
    return analyze_reference(path, name=name).profile


def _samples_for(spec, seed: int) -> np.ndarray:
    return synthesize_utterance(spec, duration_s=3.0, seed=seed, sample_rate=TARGET_SAMPLE_RATE)


# --- Verification decisions ----------------------------------------------


def test_genuine_clip_accepted() -> None:
    profile = _profile_for(SPEAKER_A, "alice")
    result = verify_samples(_samples_for(SPEAKER_A, seed=42), TARGET_SAMPLE_RATE, profile)
    assert result.accepted
    assert result.similarity >= 0.9
    assert result.margin > 0
    assert result.profile_name == "alice"


def test_impostor_clip_rejected() -> None:
    profile = _profile_for(SPEAKER_A, "alice")
    result = verify_samples(_samples_for(SPEAKER_B, seed=42), TARGET_SAMPLE_RATE, profile)
    assert not result.accepted
    assert result.similarity < 0.8
    assert result.margin < 0


def test_verify_file_matches_samples() -> None:
    profile = _profile_for(SPEAKER_B, "bob")
    path = "/tmp/voice-studio-test-verify-clip.wav"
    write_wav(path, _samples_for(SPEAKER_B, seed=7), TARGET_SAMPLE_RATE)
    result = verify_file(path, profile)
    assert result.accepted
    assert result.similarity >= 0.9


def test_threshold_moves_the_decision() -> None:
    profile = _profile_for(SPEAKER_A, "alice")
    samples = _samples_for(SPEAKER_B, seed=42)
    assert not verify_samples(samples, TARGET_SAMPLE_RATE, profile, threshold=0.85).accepted
    # A threshold below the impostor score accepts the same clip.
    assert verify_samples(samples, TARGET_SAMPLE_RATE, profile, threshold=0.5).accepted


def test_verify_rejects_bad_threshold() -> None:
    profile = _profile_for(SPEAKER_A, "alice")
    with pytest.raises(ValueError):
        verify_samples(_samples_for(SPEAKER_A, seed=1), TARGET_SAMPLE_RATE, profile, threshold=1.5)


def test_verify_rejects_empty_audio() -> None:
    profile = _profile_for(SPEAKER_A, "alice")
    with pytest.raises(ValueError):
        verify_samples(np.array([]), TARGET_SAMPLE_RATE, profile)


def test_describe_names_decision() -> None:
    profile = _profile_for(SPEAKER_A, "alice")
    result = verify_samples(_samples_for(SPEAKER_A, seed=3), TARGET_SAMPLE_RATE, profile)
    assert "accepted" in result.describe()
    assert "alice" in result.describe()


# --- Error rates ---------------------------------------------------------


def test_false_accept_rate() -> None:
    assert false_accept_rate([0.6, 0.7, 0.9], 0.85) == pytest.approx(1 / 3)
    assert false_accept_rate([0.6, 0.7], 0.85) == pytest.approx(0.0)
    assert false_accept_rate([0.9, 0.95], 0.85) == pytest.approx(1.0)


def test_false_reject_rate() -> None:
    assert false_reject_rate([0.99, 0.98, 0.5], 0.85) == pytest.approx(1 / 3)
    assert false_reject_rate([0.99, 0.98], 0.85) == pytest.approx(0.0)


def test_error_rates_need_scores() -> None:
    with pytest.raises(ValueError):
        false_accept_rate([], 0.85)
    with pytest.raises(ValueError):
        false_reject_rate([], 0.85)


def test_calibrate_finds_zero_eer_on_separated_scores() -> None:
    calibration = calibrate_threshold([0.99, 0.98, 0.97], [0.6, 0.65, 0.7])
    assert calibration.eer == pytest.approx(0.0)
    assert calibration.far == pytest.approx(0.0)
    assert calibration.frr == pytest.approx(0.0)
    assert 0.7 < calibration.threshold < 0.97


def test_calibrate_reports_overlap_honestly() -> None:
    # Genuine and impostor bands overlap: no threshold separates them.
    calibration = calibrate_threshold([0.9, 0.8, 0.7], [0.85, 0.75, 0.65])
    assert calibration.eer > 0.0
    assert calibration.threshold > 0.65


def test_calibrate_needs_both_kinds() -> None:
    with pytest.raises(ValueError):
        calibrate_threshold([], [0.6])
    with pytest.raises(ValueError):
        calibrate_threshold([0.99], [])


# --- Synthetic calibration -----------------------------------------------


def test_evaluate_verification_separates_speakers() -> None:
    report = evaluate_verification(seed=0, n_pairs=3)
    assert len(report.genuine_scores) == 6
    assert len(report.impostor_scores) == 6
    assert report.mean_genuine >= 0.95
    assert report.mean_impostor <= 0.75
    assert report.calibration is not None
    assert report.calibration.eer == pytest.approx(0.0)
    assert 0.7 < report.calibration.threshold < 0.95


def test_default_threshold_sits_in_the_empty_band() -> None:
    report = evaluate_verification(seed=0, n_pairs=3)
    assert report.calibration is not None
    assert abs(DEFAULT_VERIFY_THRESHOLD - report.calibration.threshold) < 0.05


def test_verification_report_formats() -> None:
    report = evaluate_verification(seed=0, n_pairs=2)
    text = format_verification_report(report)
    assert "speaker verification report" in text
    assert "genuine" in text
    assert "impostor" in text
    assert "Recommended threshold" in text
    assert report.headline() in text


# --- Speaker identification ----------------------------------------------


def test_identify_ranks_genuine_first() -> None:
    alice = _profile_for(SPEAKER_A, "alice")
    bob = _profile_for(SPEAKER_B, "bob")
    result = identify_samples(_samples_for(SPEAKER_A, seed=9), TARGET_SAMPLE_RATE, [alice, bob])
    assert result.best[0] == "alice"
    assert result.best[1] > 0.9
    assert result.ranked[1][0] == "bob"
    assert result.ranked[1][1] < 0.8
    assert result.identified


def test_identify_other_speaker() -> None:
    alice = _profile_for(SPEAKER_A, "alice")
    bob = _profile_for(SPEAKER_B, "bob")
    result = identify_samples(_samples_for(SPEAKER_B, seed=9), TARGET_SAMPLE_RATE, [alice, bob])
    assert result.best[0] == "bob"
    assert result.identified


def test_identify_top_n_limits_ranking() -> None:
    alice = _profile_for(SPEAKER_A, "alice")
    bob = _profile_for(SPEAKER_B, "bob")
    result = identify_samples(
        _samples_for(SPEAKER_A, seed=9), TARGET_SAMPLE_RATE, [alice, bob], top_n=1
    )
    assert len(result.ranked) == 1
    assert result.best[0] == "alice"


def test_identify_unknown_when_nothing_clears_threshold() -> None:
    alice = _profile_for(SPEAKER_A, "alice")
    bob = _profile_for(SPEAKER_B, "bob")
    result = identify_samples(
        _samples_for(SPEAKER_A, seed=9), TARGET_SAMPLE_RATE, [alice, bob], threshold=0.999
    )
    assert not result.identified
    assert "unknown speaker" in result.describe()


def test_identify_empty_library() -> None:
    result = identify_samples(_samples_for(SPEAKER_A, seed=9), TARGET_SAMPLE_RATE, [])
    assert result.best is None
    assert not result.identified
    assert "No known voices" in result.describe()


def test_identify_file_matches_samples(tmp_path) -> None:
    alice = _profile_for(SPEAKER_A, "alice")
    bob = _profile_for(SPEAKER_B, "bob")
    path = tmp_path / "clip.wav"
    write_wav(str(path), _samples_for(SPEAKER_B, seed=5), TARGET_SAMPLE_RATE)
    result = identify_file(str(path), [alice, bob])
    assert result.best[0] == "bob"
    assert result.identified


def test_identify_rejects_bad_inputs() -> None:
    alice = _profile_for(SPEAKER_A, "alice")
    with pytest.raises(ValueError):
        identify_samples(
            _samples_for(SPEAKER_A, seed=1), TARGET_SAMPLE_RATE, [alice], threshold=1.5
        )
    with pytest.raises(ValueError):
        identify_samples(_samples_for(SPEAKER_A, seed=1), TARGET_SAMPLE_RATE, [alice], top_n=0)
    with pytest.raises(ValueError):
        identify_samples(np.array([]), TARGET_SAMPLE_RATE, [alice])
