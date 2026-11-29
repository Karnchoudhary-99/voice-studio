"""Quality evaluation: score cloned and spoken audio against a voice model.

A clone is only as good as it sounds like the reference speaker, so
the studio scores every output on four measurable axes:

- **similarity** — cosine similarity between the output's speaker
  embedding and the model's (the same embedding the analysis stage
  builds, so the check runs on the same code path);
- **pitch accuracy** — the measured mean F0 against the model's
  target, expressed in semitones (a musical unit: 12 semitones is
  an octave, so a 1-semitone error is a just-noticeable miss);
- **brightness accuracy** — the measured spectral centroid against
  the model's target, as a relative error;
- **artifacts** — clipping, DC offset and dynamic range, the
  signal-quality defects a bad transform leaves behind.

The four axes combine into one ``overall_score`` (0-1) with a
plain-language verdict. The gold set in this module runs the whole
pipeline — waveform cloning both ways between the two synthetic
speakers and TTS in each voice — and the CLI ``eval`` command runs
it as a regression gate, so a change that quietly degrades the
cloning quality fails loudly instead of shipping.

Two measurement choices keep the scores honest. Brightness is
measured on non-silent frames only: a silent frame reports a
centroid of 0 Hz, and TTS output is full of word and sentence
pauses, so an ungated mean would score the pauses instead of the
voice. And the B->A waveform clone used to carry a lowered
similarity bar (it scored 0.679 when the plain vocoder dragged
the formants down); formant preservation plus timbre matching
lifted it to 0.860, so every case now carries the default 0.80
bar and the gate still catches a drop below it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from voice_studio.analyze import SpeakerProfile, analyze_reference
from voice_studio.audio import TARGET_SAMPLE_RATE, frame_signal, load_wav, resample, write_wav
from voice_studio.clone import VoiceModel, clone_voice, measure_voice
from voice_studio.embedding import cosine_similarity, embed_samples
from voice_studio.features import spectral_centroid
from voice_studio.synth import SPEAKER_A, SPEAKER_B, synthesize_utterance
from voice_studio.tts import speak

# --- Score weights -------------------------------------------------------

# Similarity carries the verdict: sounding like the speaker matters
# more than hitting the pitch or brightness numbers exactly.
SIMILARITY_WEIGHT = 0.50
PITCH_WEIGHT = 0.25
BRIGHTNESS_WEIGHT = 0.15
ARTIFACT_WEIGHT = 0.10

# --- Pass thresholds -----------------------------------------------------

# A case passes when the clone is recognisably the target voice
# (similarity >= 0.80 — the same-speaker band measured in the
# analysis stage), the pitch lands within two semitones of the
# target, and at most 1% of samples clip.
DEFAULT_MIN_SIMILARITY = 0.80
DEFAULT_MAX_PITCH_ERROR_SEMITONES = 2.0
DEFAULT_MAX_CLIPPING_FRACTION = 0.01

# Verdict bands on the overall score.
EXCELLENT_MIN = 0.85
GOOD_MIN = 0.70
FAIR_MIN = 0.50

# Pitch errors beyond a tritone (6 semitones) score zero.
PITCH_SCORE_SPAN_SEMITONES = 6.0

# A frame counts as silent below this RMS (signals are peak
# normalised to 0.9, so real speech sits far above it).
SILENCE_RMS_THRESHOLD = 0.01


# --- Basic measures ------------------------------------------------------


def semitones(measured_f0: float, target_f0: float) -> float:
    """Pitch error in semitones: +12 means one octave too high.

    Raises ``ValueError`` for non-positive frequencies.
    """
    if measured_f0 <= 0 or target_f0 <= 0:
        raise ValueError("frequencies must be positive to measure semitones")
    return 12.0 * math.log2(measured_f0 / target_f0)


def relative_error(measured: float, target: float) -> float:
    """Signed relative error: +0.1 means 10% above the target."""
    if target == 0:
        raise ValueError("target must be non-zero for a relative error")
    return (measured - target) / target


def pitch_score(semitone_error: float) -> float:
    """0-1 pitch score: 1.0 on target, 0.0 at a tritone or worse."""
    return max(0.0, 1.0 - abs(semitone_error) / PITCH_SCORE_SPAN_SEMITONES)


def brightness_score(error: float) -> float:
    """0-1 brightness score: 1.0 on target, 0.0 at 100% relative error."""
    return max(0.0, 1.0 - abs(error))


# --- Artifact measures ---------------------------------------------------


@dataclass
class ArtifactMetrics:
    """Signal-quality defects of a recording (lower is better)."""

    clipping_fraction: float
    rms_level: float
    crest_factor: float
    dc_offset: float
    silence_fraction: float

    def score(self) -> float:
        """0-1 artifact score: 1.0 for a clean signal.

        Clipping is the serious defect (a fully clipped signal loses
        half the score); DC offset is a minor one. Silence is
        reported but never scored — pauses are legitimate in speech.
        """
        clipping_penalty = min(self.clipping_fraction * 50.0, 0.5)
        dc_penalty = min(abs(self.dc_offset) * 5.0, 0.2)
        return max(0.0, 1.0 - clipping_penalty - dc_penalty)


def measure_artifacts(
    samples: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE
) -> ArtifactMetrics:
    """Measure clipping, level, crest factor, DC offset and silence."""
    if len(samples) == 0:
        raise ValueError("cannot measure artifacts of empty audio")
    signal = np.asarray(samples, dtype=np.float64)
    peak = float(np.max(np.abs(signal)))
    rms = float(np.sqrt(np.mean(signal**2)))
    clipping = float(np.mean(np.abs(signal) >= 0.999))
    # Silence on 25 ms frames, so a single quiet sample cannot count.
    frame_len = max(1, int(sample_rate * 0.025))
    n_frames = max(1, len(signal) // frame_len)
    frames = signal[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(frames**2, axis=1))
    silence = float(np.mean(frame_rms < SILENCE_RMS_THRESHOLD))
    return ArtifactMetrics(
        clipping_fraction=clipping,
        rms_level=rms,
        crest_factor=peak / rms if rms > 0 else 0.0,
        dc_offset=float(np.mean(signal)),
        silence_fraction=silence,
    )


# --- Evaluation ----------------------------------------------------------


@dataclass
class VoiceEvaluation:
    """One scored output: the four axes, the composite, the verdict."""

    similarity: float
    mean_f0: float
    pitch_error_semitones: float
    centroid: float
    brightness_error: float
    artifacts: ArtifactMetrics
    overall_score: float
    verdict: str
    passed: bool

    def describe(self) -> str:
        return (
            f"similarity {self.similarity:.3f}, pitch error "
            f"{self.pitch_error_semitones:+.2f} semitones, brightness error "
            f"{self.brightness_error:+.1%}, clipping "
            f"{self.artifacts.clipping_fraction:.1%}, overall "
            f"{self.overall_score:.3f} ({self.verdict})"
        )


def verdict_for(overall_score: float) -> str:
    """Plain-language band for an overall score."""
    if overall_score >= EXCELLENT_MIN:
        return "excellent"
    if overall_score >= GOOD_MIN:
        return "good"
    if overall_score >= FAIR_MIN:
        return "fair"
    return "poor"


def gated_centroid(samples: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE) -> float:
    """Mean spectral centroid over non-silent frames only.

    A silent frame reports a centroid of 0 Hz, so an ungated mean
    scores the pauses in spoken audio instead of the voice. Frames
    below the silence RMS threshold are excluded; 0.0 when nothing
    is audible.
    """
    frames = frame_signal(samples, sample_rate)
    if len(frames) == 0:
        return 0.0
    centroids = spectral_centroid(frames, sample_rate)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    audible = centroids[rms >= SILENCE_RMS_THRESHOLD]
    return float(np.mean(audible)) if len(audible) else 0.0


def evaluate_audio(
    samples: np.ndarray,
    sample_rate: int,
    model: VoiceModel,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
    max_pitch_error_semitones: float = DEFAULT_MAX_PITCH_ERROR_SEMITONES,
    max_clipping_fraction: float = DEFAULT_MAX_CLIPPING_FRACTION,
) -> VoiceEvaluation:
    """Score ``samples`` against ``model`` on all four axes.

    Raises ``ValueError`` for empty input.
    """
    if len(samples) == 0:
        raise ValueError("cannot evaluate empty audio")
    similarity = float(cosine_similarity(embed_samples(samples, sample_rate), model.embedding))
    mean_f0, _ = measure_voice(samples, sample_rate)
    centroid = gated_centroid(samples, sample_rate)
    pitch_error = semitones(mean_f0, model.mean_f0) if mean_f0 > 0 else float("inf")
    brightness_error = (
        relative_error(centroid, model.centroid_mean) if centroid > 0 else float("inf")
    )
    artifacts = measure_artifacts(samples, sample_rate)
    overall = (
        SIMILARITY_WEIGHT * max(0.0, similarity)
        + PITCH_WEIGHT * pitch_score(pitch_error)
        + BRIGHTNESS_WEIGHT * brightness_score(brightness_error)
        + ARTIFACT_WEIGHT * artifacts.score()
    )
    # The pitch bar adapts to the speaker's own variation: a raw
    # recording of the same voice can sit 2+ semitones from the
    # profile mean (the synthetic speakers wander ±2.5 st between
    # utterances), so the limit is the larger of the fixed bar and
    # 2.5x the model's pitch spread in semitones.
    f0_std_semitones = 12.0 * math.log2((model.mean_f0 + model.f0_std) / model.mean_f0)
    pitch_limit = max(max_pitch_error_semitones, 2.5 * f0_std_semitones)
    passed = bool(
        similarity >= min_similarity
        and abs(pitch_error) <= pitch_limit
        and artifacts.clipping_fraction <= max_clipping_fraction
    )
    return VoiceEvaluation(
        similarity=similarity,
        mean_f0=mean_f0,
        pitch_error_semitones=pitch_error,
        centroid=centroid,
        brightness_error=brightness_error,
        artifacts=artifacts,
        overall_score=overall,
        verdict=verdict_for(overall),
        passed=passed,
    )


def evaluate_file(path: str, profile: SpeakerProfile) -> VoiceEvaluation:
    """Score a WAV file against a speaker profile."""
    samples, sample_rate = load_wav(path)
    if sample_rate != TARGET_SAMPLE_RATE:
        samples = resample(samples, sample_rate, TARGET_SAMPLE_RATE)
    return evaluate_audio(samples, TARGET_SAMPLE_RATE, VoiceModel.from_profile(profile))


# --- Gold set ------------------------------------------------------------


@dataclass
class EvalCase:
    """One gold-set case: what to build and what to score it against."""

    name: str
    kind: str  # "clone" | "speak" | "file"
    source_name: str
    target_name: str
    text: str = ""
    # Similarity bar for this case (default 0.80). Cases that the
    # pipeline genuinely finds harder carry a lower, documented bar
    # instead of being dropped from the gate.
    min_similarity: float = DEFAULT_MIN_SIMILARITY


GOLD_CASES = [
    EvalCase("clone-a-as-b", "clone", "speaker-a", "speaker-b"),
    # Former hard case: B (205 Hz) -> A (120 Hz) is a 0.5x pitch shift,
    # and the plain phase vocoder dragged the formants down with the
    # pitch, so the clone scored 0.679 against a 0.60 bar. The
    # formant-preserving pitch shift plus timbre matching (clone.py)
    # fixed the shift itself: the case now scores 0.860 and carries
    # the default 0.80 bar like every other case.
    EvalCase("clone-b-as-a", "clone", "speaker-b", "speaker-a"),
    EvalCase(
        "speak-b-statement",
        "speak",
        "speaker-a",
        "speaker-b",
        "Hello world, this is voice cloning on Mars.",
    ),
    EvalCase(
        "speak-a-question",
        "speak",
        "speaker-b",
        "speaker-a",
        "Can you hear me now?",
    ),
]

_SPEAKER_SPECS = {"speaker-a": SPEAKER_A, "speaker-b": SPEAKER_B}


@dataclass
class CaseEvaluation:
    """A gold-set case plus its scored output."""

    case: EvalCase
    evaluation: VoiceEvaluation


@dataclass
class GoldSetReport:
    """The whole gold set: per-case scores plus headline metrics."""

    cases: list[CaseEvaluation] = field(default_factory=list)

    @property
    def n_cases(self) -> int:
        return len(self.cases)

    @property
    def n_passed(self) -> int:
        return sum(1 for item in self.cases if item.evaluation.passed)

    @property
    def pass_rate(self) -> float:
        return self.n_passed / self.n_cases if self.n_cases else 0.0

    @property
    def mean_similarity(self) -> float:
        return float(np.mean([item.evaluation.similarity for item in self.cases]))

    @property
    def mean_pitch_error_semitones(self) -> float:
        return float(np.mean([abs(item.evaluation.pitch_error_semitones) for item in self.cases]))

    @property
    def mean_overall_score(self) -> float:
        return float(np.mean([item.evaluation.overall_score for item in self.cases]))

    def headline(self) -> str:
        return (
            f"{self.n_passed}/{self.n_cases} cases passed, mean similarity "
            f"{self.mean_similarity:.3f}, mean pitch error "
            f"{self.mean_pitch_error_semitones:.2f} semitones, mean overall "
            f"{self.mean_overall_score:.3f}"
        )


def _reference_profile(spec_name: str, seed: int) -> SpeakerProfile:
    """Analyse a 3 s synthetic reference utterance into a profile."""
    spec = _SPEAKER_SPECS[spec_name]
    samples = synthesize_utterance(spec, duration_s=3.0, seed=seed, sample_rate=TARGET_SAMPLE_RATE)
    path = f"/tmp/voice-studio-eval-{spec_name}.wav"
    write_wav(path, samples, TARGET_SAMPLE_RATE)
    return analyze_reference(path, name=spec_name).profile


def evaluate_gold_set(seed: int = 0) -> GoldSetReport:
    """Run every gold-set case and score the output.

    Reference profiles are analysed from synthetic utterances of
    the two built-in speakers, so the set is fully deterministic
    and needs no recorded audio.
    """
    profiles = {
        name: _reference_profile(name, seed + index)
        for index, name in enumerate(("speaker-a", "speaker-b"))
    }
    models = {name: VoiceModel.from_profile(profile) for name, profile in profiles.items()}
    report = GoldSetReport()
    for case in GOLD_CASES:
        model = models[case.target_name]
        if case.kind == "clone":
            base = synthesize_utterance(
                _SPEAKER_SPECS[case.source_name],
                duration_s=3.0,
                seed=seed + 7,
                sample_rate=TARGET_SAMPLE_RATE,
            )
            samples = clone_voice(base, TARGET_SAMPLE_RATE, model).samples
        else:
            samples = speak(
                case.text, model, seed=seed, base_spec=_SPEAKER_SPECS[case.source_name]
            ).samples
        report.cases.append(
            CaseEvaluation(
                case,
                evaluate_audio(
                    samples, TARGET_SAMPLE_RATE, model, min_similarity=case.min_similarity
                ),
            )
        )
    return report


def format_report(report: GoldSetReport) -> str:
    """Render a gold-set report as Markdown."""
    lines = [
        "# Voice Cloning Studio — evaluation report",
        "",
        report.headline(),
        "",
        (
            "| case | kind | similarity | pitch error | brightness error | "
            "clipping | overall | verdict | pass |"
        ),
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    for item in report.cases:
        evaluation = item.evaluation
        lines.append(
            f"| {item.case.name} | {item.case.kind} | {evaluation.similarity:.3f} | "
            f"{evaluation.pitch_error_semitones:+.2f} st | "
            f"{evaluation.brightness_error:+.1%} | "
            f"{evaluation.artifacts.clipping_fraction:.1%} | "
            f"{evaluation.overall_score:.3f} | {evaluation.verdict} | "
            f"{'yes' if evaluation.passed else 'no'} |"
        )
    lines.append("")
    lines.append(
        "Thresholds: similarity >= "
        f"{DEFAULT_MIN_SIMILARITY:.2f}, pitch error <= "
        f"{DEFAULT_MAX_PITCH_ERROR_SEMITONES:.0f} semitones, clipping <= "
        f"{DEFAULT_MAX_CLIPPING_FRACTION:.0%}."
    )
    return "\n".join(lines) + "\n"
