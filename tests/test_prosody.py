"""Tests for prosody transfer (prosody.py)."""

import numpy as np
import pytest

from voice_studio.analyze import analyze_reference
from voice_studio.audio import TARGET_SAMPLE_RATE, frame_signal, write_wav
from voice_studio.clone import VoiceModel
from voice_studio.features import pitch_track
from voice_studio.prosody import (
    ProsodyContour,
    apply_prosody,
    extract_prosody,
    sample_contour,
    speak_with_prosody,
)
from voice_studio.synth import N_HARMONICS, SPEAKER_B, formant_weight, synthesize_utterance
from voice_studio.tts import plan_segments

SR = TARGET_SAMPLE_RATE
TEXT = "hello world this is a test sentence for prosody"


def _ramp_utterance(
    f0_start: float,
    f0_end: float,
    duration_s: float = 2.5,
    amp_start: float = 1.0,
    amp_end: float = 1.0,
) -> np.ndarray:
    """Harmonic-stack utterance whose pitch ramps linearly (phase-continuous)."""
    n = int(duration_s * SR)
    f0 = np.linspace(f0_start, f0_end, n)
    phase = 2 * np.pi * np.cumsum(f0) / SR
    harmonics = np.arange(1, N_HARMONICS + 1, dtype=np.float64)
    weights = (
        formant_weight(harmonics * ((f0_start + f0_end) / 2.0), SPEAKER_B.formants) / harmonics
    )
    signal = sum(w * np.sin(h * phase) for h, w in zip(harmonics, weights))
    signal = signal * np.linspace(amp_start, amp_end, n)
    peak = float(np.max(np.abs(signal)))
    return (signal * (0.8 / peak)).astype(np.float32)


def _half_mean_f0(samples: np.ndarray) -> tuple[float, float]:
    """Mean voiced F0 of the first and second halves of ``samples``."""
    frames = frame_signal(samples, SR, frame_ms=50.0, hop_ms=10.0)
    f0s = pitch_track(frames, SR)
    half = len(f0s) // 2
    first = f0s[:half][f0s[:half] > 0]
    second = f0s[half:][f0s[half:] > 0]
    return float(np.mean(first)), float(np.mean(second))


def _bob_model(tmp_path) -> VoiceModel:
    # A normal syllabic reference: a constant-pitch ramp makes a poor
    # profile (plain speak only scores ~0.58 against it), while a
    # syllabic reference scores ~0.93 — the ramp is a prosody source,
    # not a voice reference.
    reference = tmp_path / "reference-b.wav"
    write_wav(str(reference), synthesize_utterance(SPEAKER_B, duration_s=3.0, seed=1), SR)
    profile = analyze_reference(str(reference), name="bob").profile
    return VoiceModel.from_profile(profile)


def test_extract_prosody_tracks_rising_pitch():
    contour = extract_prosody(_ramp_utterance(150, 300))
    # Median of a 150->300 Hz ramp is ~225 Hz.
    assert 200 <= contour.source_median_f0 <= 250
    assert contour.voiced_fraction > 0.9
    early, _ = sample_contour(contour, 0.05)
    late, _ = sample_contour(contour, 0.95)
    # 150 Hz is ~-7 semitones from 225 Hz; 300 Hz is ~+5.
    assert early < -4.0
    assert late > 3.0
    assert "225" in contour.describe() or "median pitch" in contour.describe()


def test_extract_prosody_rejects_silence_and_short_clips():
    with pytest.raises(ValueError, match="voiced speech"):
        extract_prosody(np.zeros(SR * 3, dtype=np.float32))
    with pytest.raises(ValueError, match="too short"):
        extract_prosody(_ramp_utterance(150, 300, duration_s=0.2))


def test_sample_contour_clamps_position_to_the_ends():
    contour = extract_prosody(_ramp_utterance(150, 300))
    assert sample_contour(contour, -1.0) == sample_contour(contour, 0.0)
    assert sample_contour(contour, 2.0) == sample_contour(contour, 1.0)


def test_apply_prosody_flat_contour_leaves_plan_unchanged():
    plan = plan_segments(TEXT, SPEAKER_B)
    flat = ProsodyContour(
        semitones=np.zeros(250),
        energy_db=np.zeros(250),
        voiced=np.ones(250, dtype=bool),
        frame_hop_s=0.01,
        duration_s=2.5,
        source_median_f0=225.0,
        voiced_fraction=1.0,
    )
    applied = apply_prosody(plan, flat)
    for before, after in zip(plan, applied):
        assert before.f0_factor == pytest.approx(after.f0_factor)
        assert after.energy == pytest.approx(1.0)


def test_apply_prosody_transfers_rising_pitch_and_leaves_pauses():
    contour = extract_prosody(_ramp_utterance(150, 300))
    plan = plan_segments(TEXT, SPEAKER_B)
    applied = apply_prosody(plan, contour)
    sounded = [s for s in applied if s.kind != "pause"]
    assert sounded[0].f0_factor < sounded[-1].f0_factor
    pauses = [s for s in applied if s.kind == "pause"]
    assert pauses and all(p.energy == pytest.approx(1.0) for p in pauses)


def test_apply_prosody_clips_extreme_offsets():
    plan = plan_segments("hello", SPEAKER_B)
    for offset, low, high in ((12.0, 1.6, 1.7), (-12.0, 0.6, 0.7)):
        contour = ProsodyContour(
            semitones=np.full(250, offset),
            energy_db=np.zeros(250),
            voiced=np.ones(250, dtype=bool),
            frame_hop_s=0.01,
            duration_s=2.5,
            source_median_f0=225.0,
            voiced_fraction=1.0,
        )
        applied = apply_prosody(plan, contour)
        sounded = [s for s in applied if s.kind != "pause"]
        assert all(low <= s.f0_factor <= high for s in sounded)


def test_apply_prosody_transfers_energy():
    contour = extract_prosody(_ramp_utterance(190, 190, amp_start=1.0, amp_end=0.3))
    _, loud = sample_contour(contour, 0.1)
    _, quiet = sample_contour(contour, 0.9)
    assert loud > quiet
    plan = plan_segments(TEXT, SPEAKER_B)
    applied = apply_prosody(plan, contour)
    sounded = [s for s in applied if s.kind != "pause"]
    assert sounded[0].energy > sounded[-1].energy


def test_speak_with_prosody_transfers_rising_contour(tmp_path):
    model = _bob_model(tmp_path)
    source = _ramp_utterance(150, 300)
    result = speak_with_prosody(TEXT, model, source, seed=1)
    first, second = _half_mean_f0(result.samples)
    # The borrowed rising contour overcomes the planner's declarative
    # fall: the second half of the output is clearly higher pitched.
    assert second >= 1.08 * first
    assert result.similarity >= 0.80
    assert result.text == TEXT


def test_speak_with_prosody_rejects_silence(tmp_path):
    model = _bob_model(tmp_path)
    with pytest.raises(ValueError, match="voiced speech"):
        speak_with_prosody(TEXT, model, np.zeros(SR * 3, dtype=np.float32), seed=1)


def test_prosody_cli_command(tmp_path):
    from voice_studio.cli import main

    model_path = tmp_path / "reference-b.wav"
    write_wav(str(model_path), synthesize_utterance(SPEAKER_B, duration_s=3.0, seed=1), SR)
    profile_path = tmp_path / "bob.json"
    assert main(["analyze", str(model_path), "--name", "bob", "--save", str(profile_path)]) == 0
    source_path = tmp_path / "source.wav"
    write_wav(str(source_path), _ramp_utterance(150, 300), SR)
    out_path = tmp_path / "spoken.wav"
    assert (
        main(
            [
                "prosody",
                str(source_path),
                str(profile_path),
                "--text",
                TEXT,
                "--out",
                str(out_path),
            ]
        )
        == 0
    )
    assert out_path.exists() and out_path.stat().st_size > 0
    assert main(["prosody", "/nonexistent/nope.wav", "--text", TEXT, "--out", str(out_path)]) == 2
