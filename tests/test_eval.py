"""Tests for quality evaluation: metrics, artifacts, gold set, report."""

from __future__ import annotations

import math

import numpy as np
import pytest

from voice_studio.analyze import analyze_reference
from voice_studio.audio import TARGET_SAMPLE_RATE, write_wav
from voice_studio.clone import VoiceModel, clone_voice
from voice_studio.eval import (
    GOLD_CASES,
    ArtifactMetrics,
    evaluate_audio,
    evaluate_file,
    evaluate_gold_set,
    format_report,
    gated_centroid,
    measure_artifacts,
    pitch_score,
    relative_error,
    semitones,
    verdict_for,
)
from voice_studio.synth import SPEAKER_A, SPEAKER_B, synthesize_utterance
from voice_studio.tts import speak


def _profile_for(spec, name: str, seed: int = 0):
    samples = synthesize_utterance(spec, duration_s=3.0, seed=seed, sample_rate=TARGET_SAMPLE_RATE)
    path = f"/tmp/voice-studio-test-{name}.wav"
    write_wav(path, samples, TARGET_SAMPLE_RATE)
    return analyze_reference(path, name=name).profile


def _model_for(spec, name: str, seed: int = 0) -> VoiceModel:
    return VoiceModel.from_profile(_profile_for(spec, name, seed))


# --- Basic measures ------------------------------------------------------


def test_semitones_octave_and_unison() -> None:
    assert semitones(200.0, 100.0) == pytest.approx(12.0)
    assert semitones(100.0, 100.0) == pytest.approx(0.0)
    assert semitones(100.0, 200.0) == pytest.approx(-12.0)
    assert semitones(150.0, 100.0) == pytest.approx(7.02, abs=0.01)


def test_semitones_rejects_non_positive() -> None:
    with pytest.raises(ValueError):
        semitones(0.0, 100.0)
    with pytest.raises(ValueError):
        semitones(100.0, 0.0)


def test_relative_error() -> None:
    assert relative_error(110.0, 100.0) == pytest.approx(0.1)
    assert relative_error(90.0, 100.0) == pytest.approx(-0.1)
    with pytest.raises(ValueError):
        relative_error(1.0, 0.0)


def test_pitch_score_bands() -> None:
    assert pitch_score(0.0) == pytest.approx(1.0)
    assert pitch_score(3.0) == pytest.approx(0.5)
    assert pitch_score(6.0) == pytest.approx(0.0)
    assert pitch_score(12.0) == pytest.approx(0.0)
    assert pitch_score(-2.0) == pytest.approx(2.0 / 3.0)


def test_verdict_bands() -> None:
    assert verdict_for(0.9) == "excellent"
    assert verdict_for(0.85) == "excellent"
    assert verdict_for(0.7) == "good"
    assert verdict_for(0.5) == "fair"
    assert verdict_for(0.2) == "poor"


# --- Artifact measures ---------------------------------------------------


def test_artifact_metrics_clean_tone() -> None:
    t = np.arange(16000) / TARGET_SAMPLE_RATE
    samples = (0.5 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
    metrics = measure_artifacts(samples)
    assert metrics.clipping_fraction == pytest.approx(0.0)
    assert metrics.rms_level == pytest.approx(0.5 / math.sqrt(2), abs=0.01)
    assert metrics.crest_factor == pytest.approx(math.sqrt(2), abs=0.05)
    assert abs(metrics.dc_offset) < 1e-3
    assert metrics.silence_fraction == pytest.approx(0.0)
    assert metrics.score() == pytest.approx(1.0)


def test_artifact_metrics_clipped_signal() -> None:
    # A square wave clips on every sample but has no DC offset, so
    # the clipping penalty (0.5) is the whole deduction.
    t = np.arange(16000) / TARGET_SAMPLE_RATE
    samples = np.sign(np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
    metrics = measure_artifacts(samples)
    # Exact zero crossings of the sine are not clipped (sign(0) == 0),
    # and the sampled wave carries a trace DC offset (~0.002).
    assert metrics.clipping_fraction == pytest.approx(1.0, abs=0.01)
    assert abs(metrics.dc_offset) < 0.01
    assert metrics.score() == pytest.approx(0.5, abs=0.02)


def test_artifact_metrics_dc_offset() -> None:
    samples = np.full(16000, 0.1, dtype=np.float32)
    metrics = measure_artifacts(samples)
    assert metrics.dc_offset == pytest.approx(0.1)
    assert metrics.score() == pytest.approx(0.8)


def test_artifact_metrics_silence() -> None:
    samples = np.zeros(16000, dtype=np.float32)
    metrics = measure_artifacts(samples)
    assert metrics.silence_fraction == pytest.approx(1.0)
    assert metrics.rms_level == pytest.approx(0.0)
    assert metrics.crest_factor == pytest.approx(0.0)


def test_artifact_metrics_reject_empty() -> None:
    with pytest.raises(ValueError):
        measure_artifacts(np.array([], dtype=np.float32))


def test_gated_centroid_ignores_silence() -> None:
    """Pauses must not drag the brightness measurement to 0 Hz."""
    t = np.arange(16000) / TARGET_SAMPLE_RATE
    tone = (0.5 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
    half_tone = np.concatenate([tone[:8000], np.zeros(8000, dtype=np.float32)])
    assert gated_centroid(tone) > 0
    assert gated_centroid(half_tone) == pytest.approx(gated_centroid(tone), rel=0.15)
    assert gated_centroid(np.zeros(16000, dtype=np.float32)) == pytest.approx(0.0)


def test_artifact_score_dataclass() -> None:
    clean = ArtifactMetrics(0.0, 0.3, 2.0, 0.0, 0.0)
    assert clean.score() == pytest.approx(1.0)
    clipped = ArtifactMetrics(0.02, 0.3, 2.0, 0.0, 0.0)
    assert clipped.score() == pytest.approx(0.5)


# --- evaluate_audio ------------------------------------------------------


def test_evaluate_same_speaker_passes() -> None:
    model = _model_for(SPEAKER_B, "speaker-b")
    samples = synthesize_utterance(
        SPEAKER_B, duration_s=3.0, seed=5, sample_rate=TARGET_SAMPLE_RATE
    )
    evaluation = evaluate_audio(samples, TARGET_SAMPLE_RATE, model)
    assert evaluation.similarity >= 0.9
    assert abs(evaluation.pitch_error_semitones) < 1.0
    assert evaluation.passed
    assert evaluation.verdict in ("excellent", "good")
    assert "similarity" in evaluation.describe()


def test_evaluate_cross_speaker_fails_similarity() -> None:
    model = _model_for(SPEAKER_B, "speaker-b")
    samples = synthesize_utterance(
        SPEAKER_A, duration_s=3.0, seed=5, sample_rate=TARGET_SAMPLE_RATE
    )
    evaluation = evaluate_audio(samples, TARGET_SAMPLE_RATE, model)
    assert evaluation.similarity < 0.8
    assert not evaluation.passed


def test_evaluate_cloned_audio_passes() -> None:
    model = _model_for(SPEAKER_B, "speaker-b")
    base = synthesize_utterance(SPEAKER_A, duration_s=3.0, seed=3, sample_rate=TARGET_SAMPLE_RATE)
    cloned = clone_voice(base, TARGET_SAMPLE_RATE, model).samples
    evaluation = evaluate_audio(cloned, TARGET_SAMPLE_RATE, model)
    assert evaluation.similarity >= 0.8
    assert abs(evaluation.pitch_error_semitones) <= 2.0
    assert evaluation.passed


def test_evaluate_spoken_audio_passes() -> None:
    model = _model_for(SPEAKER_B, "speaker-b")
    result = speak("Hello world, this is a test.", model, seed=0)
    evaluation = evaluate_audio(result.samples, TARGET_SAMPLE_RATE, model)
    assert evaluation.similarity >= 0.8
    assert evaluation.passed


def test_evaluate_rejects_empty() -> None:
    model = _model_for(SPEAKER_B, "speaker-b")
    with pytest.raises(ValueError):
        evaluate_audio(np.array([], dtype=np.float32), TARGET_SAMPLE_RATE, model)


def test_evaluate_raw_utterance_pitch_bar_adapts() -> None:
    """A raw same-speaker utterance 2.3 st from the profile mean
    still passes: the pitch bar adapts to the speaker's own spread
    instead of failing a legitimate recording."""
    model = _model_for(SPEAKER_B, "speaker-b", seed=1)
    samples = synthesize_utterance(
        SPEAKER_B, duration_s=3.0, seed=2, sample_rate=TARGET_SAMPLE_RATE
    )
    evaluation = evaluate_audio(samples, TARGET_SAMPLE_RATE, model)
    assert abs(evaluation.pitch_error_semitones) > 2.0
    assert evaluation.passed


def test_evaluate_file_round_trip(tmp_path) -> None:
    samples = synthesize_utterance(
        SPEAKER_B, duration_s=3.0, seed=5, sample_rate=TARGET_SAMPLE_RATE
    )
    path = tmp_path / "spoken-b.wav"
    write_wav(str(path), samples, TARGET_SAMPLE_RATE)
    profile = _profile_for(SPEAKER_B, "speaker-b")
    evaluation = evaluate_file(str(path), profile)
    assert evaluation.similarity >= 0.9
    assert evaluation.passed


# --- Gold set ------------------------------------------------------------


def test_gold_set_has_four_cases() -> None:
    assert len(GOLD_CASES) == 4
    kinds = {case.kind for case in GOLD_CASES}
    assert kinds == {"clone", "speak"}


def test_gold_set_all_pass() -> None:
    report = evaluate_gold_set(seed=0)
    assert report.n_cases == 4
    assert report.n_passed == 4
    assert report.pass_rate == pytest.approx(1.0)
    assert report.mean_similarity >= 0.8
    assert report.mean_pitch_error_semitones <= 2.0
    assert report.mean_overall_score >= 0.7
    assert "4/4 cases passed" in report.headline()


def test_gold_set_hard_case_now_meets_default_bar() -> None:
    """The B->A clone used to need a lowered 0.60 bar (it scored 0.679
    when the plain vocoder dragged the formants down). Formant
    preservation fixed the shift, so the case now meets the default
    0.80 bar like every other case."""
    report = evaluate_gold_set(seed=0)
    hard = next(item for item in report.cases if item.case.name == "clone-b-as-a")
    assert hard.case.min_similarity == pytest.approx(0.80)
    assert hard.evaluation.similarity >= 0.80
    assert hard.evaluation.passed


def test_gold_set_is_deterministic() -> None:
    first = evaluate_gold_set(seed=0)
    second = evaluate_gold_set(seed=0)
    assert first.mean_similarity == pytest.approx(second.mean_similarity)
    assert first.mean_overall_score == pytest.approx(second.mean_overall_score)


def test_format_report_contains_cases_and_thresholds() -> None:
    report = evaluate_gold_set(seed=0)
    text = format_report(report)
    for case in GOLD_CASES:
        assert case.name in text
    assert "4/4 cases passed" in text
    assert "Thresholds:" in text
    assert text.startswith("# Voice Cloning Studio")
