"""Batch processing: run a whole job file of studio tasks in one go.

A job file is JSON::

    {
      "version": 1,
      "out_dir": "out",
      "defaults": {"voice": "Alice"},
      "jobs": [
        {"type": "speak", "text": "Hello, Mars.", "out": "hello.wav"},
        {"type": "speak", "voice": "Bob", "text": "Hi there.", "out": "bob.wav", "seed": 3},
        {"type": "clone", "wav": "base.wav", "out": "cloned.wav"},
        {"type": "analyze", "wav": ["ref.wav"], "name": "Carol", "out": "carol.json"},
        {"type": "evaluate", "wav": "clip.wav", "out": "eval.md"}
        {"type": "verify", "wav": "clip.wav", "out": "verify.md"}
      ]
    }

Task types:

- ``speak`` — speak ``text`` in a cloned voice; writes a WAV.
  Optional ``"style"`` picks a speaking style (default neutral).
  Optional ``"ssml": true`` parses ``text`` as SSML-lite markup.
  Optional ``"lexicon"`` is a word -> spoken spelling object.
  Optional ``"effects"`` is a list of effect names or objects
  (echo/reverb/fade/loudness).
- ``clone`` — reshape base recording ``wav`` toward a voice; writes a WAV.
- ``analyze`` — analyse one or more reference clips into a profile; writes JSON.
- ``evaluate`` — score a WAV against a voice; writes a Markdown report
  only when ``out`` is given, the verdict is always recorded.
- ``verify`` — accept or reject a WAV against a claimed voice; a
  rejected clip fails the task (like a failed evaluation), and
  ``out`` writes a one-line Markdown verdict when given.
- ``identify`` — rank a WAV against every voice in the library and
  report the closest matches. Optional ``"threshold"`` (default
  0.85): the task fails when no voice clears it, so an unknown
  speaker stops the batch the same way a rejected verification
  does. Optional ``"top_n"`` (default 3) caps the ranking, and
  ``"out"`` writes the ranking as Markdown when given.
- ``matrix`` — compare every library voice against every other and
  write the similarity matrix. ``"out"`` writes the Markdown table,
  ``"json_out"`` the machine-readable JSON; optional ``"threshold"``
  (default 0.95) sets the duplicate-cluster bar.
- ``quality`` — score a reference recording before cloning it
  (verdict, measurements, issues, tips). The task fails when the
  verdict is ``"poor"`` — a bad reference should stop the batch
  before a clone is built from it. ``"out"`` writes the assessment
  as Markdown when given.
- ``dialogue`` — render a scripted conversation (``"script"`` inline,
  or ``"script_file"`` relative to the job file) in the library's
  voices; writes a WAV. Optional ``"gap_s"`` / ``"crossfade_ms"`` /
  ``"seed"`` steer the join.
- ``narrate`` — render a long-form narration document (``"document"``
  inline, or ``"document_file"`` relative to the job file) in the
  library's voices; writes a WAV, and SRT captions to ``"srt_out"``
  when given. Optional ``"seed"`` / ``"chapter_gap_s"`` /
  ``"paragraph_gap_s"`` / ``"default_voice"`` steer the render.

Voices come from the library by name (``"voice"``) or from a profile
file (``"profile"``); a file-level ``"defaults"`` object supplies a
voice for tasks that do not name one. Output paths are relative to
``out_dir`` when given, otherwise to the job file's directory; input
paths are relative to the job file's directory. A failed task is
recorded and the batch carries on unless ``stop_on_error`` is set.

A top-level ``"workers"`` key (1..16, default 1) runs independent
tasks concurrently on that many threads; results stay in task order,
so a parallel run reports exactly like a sequential one, only faster.
The ``voice-studio batch --workers N`` flag overrides the job file.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

from voice_studio.analyze import SpeakerProfile, analyze_reference, analyze_references
from voice_studio.audio import TARGET_SAMPLE_RATE, AudioError, load_wav, resample, write_wav
from voice_studio.clone import VoiceModel, clone_voice
from voice_studio.dialogue import parse_dialogue_script, render_dialogue
from voice_studio.effects import parse_effects
from voice_studio.embedding import cosine_similarity, embed_samples
from voice_studio.eval import evaluate_file
from voice_studio.lexicon import Lexicon
from voice_studio.library import VoiceLibrary
from voice_studio.matrix import build_matrix_report, format_matrix_report
from voice_studio.narration import parse_narration_document, render_narration, to_srt
from voice_studio.quality import assess_file
from voice_studio.tts import speak
from voice_studio.verify import (
    DEFAULT_VERIFY_THRESHOLD,
    identify_file,
    verify_file,
)

JOB_FORMAT_VERSION = 1

#: Upper bound for parallel batch workers — keeps a batch from spawning
#: an unbounded thread pool on a shared machine.
MAX_WORKERS = 16


def validate_workers(value: object) -> int:
    """Validate a ``workers`` setting (job file or CLI).

    Returns the worker count (``1`` means sequential, the historic
    behaviour). Raises ``ValueError`` for anything that is not an
    integer in ``1..MAX_WORKERS`` — note ``bool`` is rejected explicitly,
    since ``True`` is an ``int`` in Python.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"'workers' must be an integer, got {value!r}")
    if value < 1 or value > MAX_WORKERS:
        raise ValueError(f"'workers' must be between 1 and {MAX_WORKERS}, got {value}")
    return value


TASK_TYPES = (
    "speak",
    "clone",
    "analyze",
    "evaluate",
    "verify",
    "dialogue",
    "narrate",
    "identify",
    "matrix",
    "quality",
)

# Required fields per task type, beyond "type" itself.
_REQUIRED_FIELDS: dict[str, tuple[str, ...]] = {
    "speak": ("text",),
    "clone": ("wav",),
    "analyze": ("wav",),
    "evaluate": ("wav",),
    "verify": ("wav",),
    "dialogue": ("out",),
    "narrate": ("out",),
    "identify": ("wav",),
    "matrix": (),
    "quality": ("wav",),
}


@dataclass
class BatchTask:
    """One validated task from a job file, with its source line number."""

    index: int
    kind: str
    fields: dict

    def get(self, key: str, default=None):
        return self.fields.get(key, default)


@dataclass
class BatchJob:
    """A loaded job file: defaults, tasks, and where paths resolve."""

    tasks: list[BatchTask]
    defaults: dict = field(default_factory=dict)
    out_dir: str | None = None
    source_path: str = ""
    workers: int = 1

    @property
    def base_dir(self) -> str:
        """Directory input paths are resolved against."""
        return os.path.dirname(os.path.abspath(self.source_path)) if self.source_path else "."

    def input_path(self, path: str) -> str:
        """Resolve an input path relative to the job file's directory."""
        return path if os.path.isabs(path) else os.path.join(self.base_dir, path)

    def output_path(self, path: str) -> str:
        """Resolve an output path relative to ``out_dir`` (or the job dir)."""
        if os.path.isabs(path):
            return path
        root = self.out_dir or self.base_dir
        return os.path.join(root, path)


def _validate_task(raw: object, index: int) -> BatchTask:
    if not isinstance(raw, dict):
        raise TypeError(f"job {index}: each job must be an object, got {type(raw).__name__}")
    kind = raw.get("type")
    if kind not in TASK_TYPES:
        raise ValueError(
            f"job {index}: unknown type {kind!r} (expected one of {', '.join(TASK_TYPES)})"
        )
    missing = [name for name in _REQUIRED_FIELDS[kind] if name not in raw]
    if missing:
        raise ValueError(f"job {index} ({kind}): missing required field(s): {', '.join(missing)}")
    if kind == "speak" and not isinstance(raw["text"], str):
        raise ValueError(f"job {index} (speak): 'text' must be a string")
    if kind == "speak" and "style" in raw and not isinstance(raw["style"], str):
        raise ValueError(f"job {index} (speak): 'style' must be a style name string")
    if kind == "speak" and "ssml" in raw and not isinstance(raw["ssml"], bool):
        raise ValueError(f"job {index} (speak): 'ssml' must be a boolean")
    if kind == "speak" and "lexicon" in raw and raw["lexicon"] is not None:
        if not isinstance(raw["lexicon"], dict):
            raise ValueError(f"job {index} (speak): 'lexicon' must be an object")
        try:
            Lexicon(entries=raw["lexicon"])
        except (ValueError, TypeError) as exc:
            raise ValueError(f"job {index} (speak): 'lexicon' is invalid: {exc}") from exc
    if kind == "speak" and "effects" in raw and raw["effects"] is not None:
        try:
            parse_effects(raw["effects"])
        except (ValueError, TypeError) as exc:
            raise ValueError(f"job {index} (speak): 'effects' is invalid: {exc}") from exc
    if kind == "analyze" and not isinstance(raw["wav"], (str, list)):
        raise ValueError(f"job {index} (analyze): 'wav' must be a path or a list of paths")
    if kind == "identify":
        if not isinstance(raw["wav"], str):
            raise ValueError(f"job {index} (identify): 'wav' must be a path")
        if "threshold" in raw and not isinstance(raw["threshold"], (int, float)):
            raise ValueError(f"job {index} (identify): 'threshold' must be a number")
        if "threshold" in raw and not 0.0 <= raw["threshold"] <= 1.0:
            raise ValueError(f"job {index} (identify): 'threshold' must be in [0, 1]")
        if "top_n" in raw and (not isinstance(raw["top_n"], int) or isinstance(raw["top_n"], bool)):
            raise ValueError(f"job {index} (identify): 'top_n' must be an integer")
        if "top_n" in raw and raw["top_n"] < 1:
            raise ValueError(f"job {index} (identify): 'top_n' must be at least 1")
        if "out" in raw and not isinstance(raw["out"], str):
            raise ValueError(f"job {index} (identify): 'out' must be a path")
    if kind == "matrix":
        if "threshold" in raw and not isinstance(raw["threshold"], (int, float)):
            raise ValueError(f"job {index} (matrix): 'threshold' must be a number")
        if "threshold" in raw and not 0.0 <= raw["threshold"] <= 1.0:
            raise ValueError(f"job {index} (matrix): 'threshold' must be in [0, 1]")
        if "out" in raw and not isinstance(raw["out"], str):
            raise ValueError(f"job {index} (matrix): 'out' must be a path")
        if "json_out" in raw and not isinstance(raw["json_out"], str):
            raise ValueError(f"job {index} (matrix): 'json_out' must be a path")
    if kind == "quality":
        if not isinstance(raw["wav"], str):
            raise ValueError(f"job {index} (quality): 'wav' must be a path")
        if "out" in raw and not isinstance(raw["out"], str):
            raise ValueError(f"job {index} (quality): 'out' must be a path")
    if kind == "dialogue":
        has_script = isinstance(raw.get("script"), str)
        has_file = isinstance(raw.get("script_file"), str)
        if has_script == has_file:
            raise ValueError(
                f"job {index} (dialogue): give exactly one of 'script' or 'script_file'"
            )
        if "gap_s" in raw and not isinstance(raw["gap_s"], (int, float)):
            raise ValueError(f"job {index} (dialogue): 'gap_s' must be a number")
        if "crossfade_ms" in raw and not isinstance(raw["crossfade_ms"], (int, float)):
            raise ValueError(f"job {index} (dialogue): 'crossfade_ms' must be a number")
        if "seed" in raw and not isinstance(raw["seed"], int):
            raise ValueError(f"job {index} (dialogue): 'seed' must be an integer")
    if kind == "narrate":
        has_document = isinstance(raw.get("document"), str)
        has_file = isinstance(raw.get("document_file"), str)
        if has_document == has_file:
            raise ValueError(
                f"job {index} (narrate): give exactly one of 'document' or 'document_file'"
            )
        if "chapter_gap_s" in raw and not isinstance(raw["chapter_gap_s"], (int, float)):
            raise ValueError(f"job {index} (narrate): 'chapter_gap_s' must be a number")
        if "paragraph_gap_s" in raw and not isinstance(raw["paragraph_gap_s"], (int, float)):
            raise ValueError(f"job {index} (narrate): 'paragraph_gap_s' must be a number")
        if "seed" in raw and not isinstance(raw["seed"], int):
            raise ValueError(f"job {index} (narrate): 'seed' must be an integer")
        if "default_voice" in raw and not isinstance(raw["default_voice"], str):
            raise ValueError(f"job {index} (narrate): 'default_voice' must be a string")
        if "srt_out" in raw and not isinstance(raw["srt_out"], str):
            raise ValueError(f"job {index} (narrate): 'srt_out' must be a string")
    return BatchTask(index=index, kind=kind, fields=dict(raw))


def load_job_file(path: str) -> BatchJob:
    """Load and validate a batch job file.

    Raises ``ValueError`` for malformed JSON, a wrong ``version``, or
    any task that fails validation (with its index in the message),
    and ``OSError`` when the file cannot be read.
    """
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise TypeError(f"{path}: job file must be a JSON object")
    version = data.get("version", JOB_FORMAT_VERSION)
    if version != JOB_FORMAT_VERSION:
        raise ValueError(
            f"{path}: unsupported job version {version!r} (expected {JOB_FORMAT_VERSION})"
        )
    raw_jobs = data.get("jobs")
    if not isinstance(raw_jobs, list) or not raw_jobs:
        raise ValueError(f"{path}: 'jobs' must be a non-empty list")
    defaults = data.get("defaults") or {}
    if not isinstance(defaults, dict):
        raise TypeError(f"{path}: 'defaults' must be an object")
    out_dir = data.get("out_dir")
    if out_dir is not None and not isinstance(out_dir, str):
        raise ValueError(f"{path}: 'out_dir' must be a string")
    workers = validate_workers(data["workers"]) if "workers" in data else 1
    tasks = [_validate_task(raw, index) for index, raw in enumerate(raw_jobs)]
    job = BatchJob(
        tasks=tasks, defaults=defaults, out_dir=out_dir, source_path=path, workers=workers
    )
    if job.out_dir and not os.path.isabs(job.out_dir):
        # A relative out_dir lives next to the job file, not the CWD.
        job.out_dir = os.path.join(job.base_dir, job.out_dir)
    return job


# --- Results ---------------------------------------------------------------


@dataclass
class TaskResult:
    """The outcome of one task: what it produced, or why it failed."""

    index: int
    kind: str
    status: str  # "ok" | "failed" | "skipped"
    summary: str = ""
    out: str | None = None
    measurements: dict = field(default_factory=dict)
    error: str = ""
    duration_s: float = 0.0

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "type": self.kind,
            "status": self.status,
            "summary": self.summary,
            "out": self.out,
            "measurements": self.measurements,
            "error": self.error,
            "duration_s": round(self.duration_s, 3),
        }


@dataclass
class BatchResult:
    """The outcome of a whole batch run."""

    results: list[TaskResult]
    duration_s: float = 0.0

    @property
    def n_ok(self) -> int:
        return sum(1 for result in self.results if result.status == "ok")

    @property
    def n_failed(self) -> int:
        return sum(1 for result in self.results if result.status == "failed")

    @property
    def n_skipped(self) -> int:
        return sum(1 for result in self.results if result.status == "skipped")

    @property
    def passed(self) -> bool:
        return self.n_failed == 0 and self.n_skipped == 0

    def headline(self) -> str:
        return (
            f"Batch: {self.n_ok}/{len(self.results)} tasks ok, "
            f"{self.n_failed} failed, {self.n_skipped} skipped "
            f"({self.duration_s:.1f}s)"
        )

    def to_dict(self) -> dict:
        return {
            "tasks": [result.to_dict() for result in self.results],
            "ok": self.n_ok,
            "failed": self.n_failed,
            "skipped": self.n_skipped,
            "duration_s": round(self.duration_s, 3),
        }


def _resolve_profile(task: BatchTask, job: BatchJob, library: VoiceLibrary) -> SpeakerProfile:
    """Resolve a task's voice: library name, profile file, or job default."""
    voice = task.get("voice") or job.defaults.get("voice")
    profile_path = task.get("profile") or job.defaults.get("profile")
    if voice:
        try:
            return library.get(voice).profile
        except KeyError as exc:
            raise ValueError(f"voice {voice!r} is not in the library") from exc
    if profile_path:
        try:
            return SpeakerProfile.load(job.input_path(profile_path))
        except (OSError, ValueError, KeyError) as exc:
            raise ValueError(f"cannot load profile {profile_path!r}: {exc}") from exc
    raise ValueError("task needs a voice: give 'voice' (library name) or 'profile' (file)")


def _run_analyze(task: BatchTask, job: BatchJob, library: VoiceLibrary) -> TaskResult:
    del library  # analyze needs no voice, only reference clips.
    out = task.get("out")
    if not out:
        raise ValueError("analyze task needs an 'out' path for the profile JSON")
    wav = task.get("wav")
    paths = [wav] if isinstance(wav, str) else list(wav)
    resolved = [job.input_path(path) for path in paths]
    denoise = task.get("denoise")
    if len(resolved) == 1:
        result = analyze_reference(resolved[0], name=task.get("name"), denoise=bool(denoise))
    else:
        result = analyze_references(resolved, name=task.get("name"), denoise=denoise is not False)
    out_path = job.output_path(out)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    result.profile.save(out_path)
    return TaskResult(
        index=task.index,
        kind=task.kind,
        status="ok",
        summary=(
            f"analysed {len(paths)} clip(s) into voice {result.profile.name!r} "
            f"({result.profile.mean_f0:.0f} Hz, {result.n_frames} frames)"
        ),
        out=out_path,
        measurements={
            "n_references": result.profile.n_references,
            "mean_f0": round(result.profile.mean_f0, 1),
            "n_frames": result.n_frames,
        },
    )


def _run_evaluate(task: BatchTask, job: BatchJob, library: VoiceLibrary) -> TaskResult:
    from voice_studio.eval import CaseEvaluation, EvalCase, GoldSetReport, format_report

    profile = _resolve_profile(task, job, library)
    evaluation = evaluate_file(job.input_path(task.get("wav")), profile)
    out_path = None
    if task.get("out"):
        out_path = job.output_path(task.get("out"))
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        case = EvalCase("batch", task.get("wav"), profile.name, profile.name)
        report = GoldSetReport([CaseEvaluation(case, evaluation)])
        with open(out_path, "w", encoding="utf-8") as handle:
            handle.write(format_report(report))
    return TaskResult(
        index=task.index,
        kind=task.kind,
        status="ok" if evaluation.passed else "failed",
        summary=(
            f"evaluated {task.get('wav')!r} against {profile.name!r}: "
            f"{evaluation.describe()} — {'passed' if evaluation.passed else 'failed'}"
        ),
        out=out_path,
        measurements={
            "similarity": round(evaluation.similarity, 3),
            "pitch_error_semitones": round(evaluation.pitch_error_semitones, 2),
            "overall_score": round(evaluation.overall_score, 3),
            "verdict": evaluation.verdict,
            "passed": evaluation.passed,
        },
        error="" if evaluation.passed else f"evaluation failed: {evaluation.describe()}",
    )


def _run_speak(task: BatchTask, job: BatchJob, library: VoiceLibrary) -> TaskResult:
    profile = _resolve_profile(task, job, library)
    out = task.get("out")
    if not out:
        raise ValueError("speak task needs an 'out' path for the WAV")
    out_path = job.output_path(out)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    raw_lexicon = task.get("lexicon")
    lexicon = Lexicon(entries=raw_lexicon) if isinstance(raw_lexicon, dict) else None
    result = speak(
        task.get("text"),
        VoiceModel.from_profile(profile),
        seed=int(task.get("seed", 0)),
        style=task.get("style", "neutral"),
        ssml=task.get("ssml", False),
        lexicon=lexicon,
        effects=parse_effects(task.get("effects")),
    )
    write_wav(out_path, result.samples, TARGET_SAMPLE_RATE)
    return TaskResult(
        index=task.index,
        kind=task.kind,
        status="ok",
        summary=(
            f"spoke {result.n_words} words in {profile.name!r} "
            f"({result.duration_s:.1f}s, {result.style} style, "
            f"{'SSML, ' if result.ssml else ''}"
            f"{'effects ' + ', '.join(result.effects) + ', ' if result.effects else ''}"
            f"similarity {result.similarity:.3f})"
        ),
        out=out_path,
        measurements={
            "words": result.n_words,
            "duration_s": round(result.duration_s, 2),
            "mean_f0": round(result.mean_f0, 1),
            "similarity": round(result.similarity, 3),
            "style": result.style,
        },
    )


def _run_clone(task: BatchTask, job: BatchJob, library: VoiceLibrary) -> TaskResult:
    profile = _resolve_profile(task, job, library)
    out = task.get("out")
    if not out:
        raise ValueError("clone task needs an 'out' path for the WAV")
    samples, sample_rate = load_wav(job.input_path(task.get("wav")))
    if sample_rate != TARGET_SAMPLE_RATE:
        samples = resample(samples, sample_rate, TARGET_SAMPLE_RATE)
    model = VoiceModel.from_profile(profile)
    result = clone_voice(
        samples,
        TARGET_SAMPLE_RATE,
        model,
        preserve_formants=not task.get("no_formant_preservation", False),
        match_timbre=not task.get("no_timbre_match", False),
    )
    similarity = float(
        cosine_similarity(embed_samples(result.samples, TARGET_SAMPLE_RATE), model.embedding)
    )
    out_path = job.output_path(out)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    write_wav(out_path, result.samples, TARGET_SAMPLE_RATE)
    return TaskResult(
        index=task.index,
        kind=task.kind,
        status="ok",
        summary=(
            f"cloned toward {profile.name!r}: "
            f"{result.source_f0:.0f} Hz -> {result.target_f0:.0f} Hz, "
            f"similarity {similarity:.3f}"
        ),
        out=out_path,
        measurements={
            "source_f0": round(result.source_f0, 1),
            "target_f0": round(result.target_f0, 1),
            "pitch_ratio": round(result.pitch_ratio, 2),
            "similarity": round(similarity, 3),
        },
    )


def _run_verify(task: BatchTask, job: BatchJob, library: VoiceLibrary) -> TaskResult:
    profile = _resolve_profile(task, job, library)
    threshold = task.get("threshold")
    if threshold is not None and not isinstance(threshold, (int, float)):
        raise ValueError("verify task 'threshold' must be a number")
    result = verify_file(
        job.input_path(task.get("wav")),
        profile,
        threshold=float(threshold) if threshold is not None else DEFAULT_VERIFY_THRESHOLD,
    )
    out_path = None
    if task.get("out"):
        out_path = job.output_path(task.get("out"))
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as handle:
            handle.write(f"# Verification\n\n{result.describe()}\n")
    return TaskResult(
        index=task.index,
        kind=task.kind,
        status="ok" if result.accepted else "failed",
        summary=(
            f"verified {task.get('wav')!r} against {profile.name!r}: "
            f"{result.describe()} — {'accepted' if result.accepted else 'rejected'}"
        ),
        out=out_path,
        measurements={
            "similarity": round(result.similarity, 3),
            "threshold": round(result.threshold, 3),
            "accepted": result.accepted,
        },
        error="" if result.accepted else f"verification rejected: {result.describe()}",
    )


def _run_dialogue(task: BatchTask, job: BatchJob, library: VoiceLibrary) -> TaskResult:
    if task.get("script_file"):
        script_path = job.input_path(task.get("script_file"))
        with open(script_path, encoding="utf-8") as handle:
            script = handle.read()
    else:
        script = task.get("script")
    out_path = job.output_path(task.get("out"))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    result = render_dialogue(
        parse_dialogue_script(script),
        library,
        seed=int(task.get("seed", 0)),
        gap_s=float(task.get("gap_s", 0.4)),
        crossfade_ms=float(task.get("crossfade_ms", 0.0)),
    )
    write_wav(out_path, result.samples, TARGET_SAMPLE_RATE)
    return TaskResult(
        index=task.index,
        kind=task.kind,
        status="ok",
        summary=result.describe(),
        out=out_path,
        measurements={
            "lines": result.n_lines,
            "words": result.n_words,
            "duration_s": round(result.duration_s, 2),
            "mean_similarity": round(result.mean_similarity, 3),
        },
    )


def _run_narrate(task: BatchTask, job: BatchJob, library: VoiceLibrary) -> TaskResult:
    if task.get("document_file"):
        document_path = job.input_path(task.get("document_file"))
        with open(document_path, encoding="utf-8") as handle:
            document = handle.read()
    else:
        document = task.get("document")
    out_path = job.output_path(task.get("out"))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    result = render_narration(
        parse_narration_document(document),
        library,
        seed=int(task.get("seed", 0)),
        chapter_gap_s=float(task.get("chapter_gap_s", 1.0)),
        paragraph_gap_s=float(task.get("paragraph_gap_s", 0.6)),
        default_voice=task.get("default_voice") or job.defaults.get("voice"),
    )
    write_wav(out_path, result.samples, TARGET_SAMPLE_RATE)
    srt_path = None
    if task.get("srt_out"):
        srt_path = job.output_path(task.get("srt_out"))
        os.makedirs(os.path.dirname(os.path.abspath(srt_path)), exist_ok=True)
        with open(srt_path, "w", encoding="utf-8") as handle:
            handle.write(to_srt(result))
    return TaskResult(
        index=task.index,
        kind=task.kind,
        status="ok",
        summary=result.describe() + (f" — captions in {srt_path}" if srt_path else ""),
        out=out_path,
        measurements={
            "chapters": result.n_chapters,
            "words": result.n_words,
            "duration_s": round(result.duration_s, 2),
            "mean_similarity": round(result.mean_similarity, 3),
            "srt": srt_path is not None,
        },
    )


def _run_identify(task: BatchTask, job: BatchJob, library: VoiceLibrary) -> TaskResult:
    profiles = [entry.profile for entry in library.list_voices()]
    result = identify_file(
        job.input_path(task.get("wav")),
        profiles,
        threshold=float(task.get("threshold", DEFAULT_VERIFY_THRESHOLD)),
        top_n=int(task.get("top_n", 3)),
    )
    if result.best is None:
        summary = f"identified {task.get('wav')!r}: library is empty"
    else:
        name, similarity = result.best
        summary = (
            f"identified {task.get('wav')!r}: closest {name!r} "
            f"at {similarity:.3f} — "
            f"{'identified' if result.identified else 'below threshold'}"
        )
    out_path = None
    if task.get("out"):
        out_path = job.output_path(task.get("out"))
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as handle:
            handle.write(f"# Identification\n\nClip: `{task.get('wav')}`\n\n{result.describe()}\n")
    return TaskResult(
        index=task.index,
        kind=task.kind,
        status="ok" if result.identified else "failed",
        summary=summary,
        out=out_path,
        measurements={
            "best": result.best[0] if result.best else None,
            "similarity": round(result.best[1], 3) if result.best else None,
            "threshold": round(result.threshold, 3),
            "identified": result.identified,
            "ranked": [[name, round(similarity, 3)] for name, similarity in result.ranked],
        },
        error="" if result.identified else f"no voice clears the {result.threshold:.2f} threshold",
    )


def _run_matrix(task: BatchTask, job: BatchJob, library: VoiceLibrary) -> TaskResult:
    from voice_studio.matrix import DEFAULT_MATRIX_THRESHOLD

    report = build_matrix_report(
        library,
        threshold=float(task.get("threshold", DEFAULT_MATRIX_THRESHOLD)),
    )
    out_path = None
    if task.get("out"):
        out_path = job.output_path(task.get("out"))
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as handle:
            handle.write(format_matrix_report(report))
    json_path = None
    if task.get("json_out"):
        json_path = job.output_path(task.get("json_out"))
        os.makedirs(os.path.dirname(os.path.abspath(json_path)), exist_ok=True)
        with open(json_path, "w", encoding="utf-8") as handle:
            handle.write(report.to_json())
    return TaskResult(
        index=task.index,
        kind=task.kind,
        status="ok",
        summary=report.headline(),
        out=out_path,
        measurements={
            "n_voices": report.n_voices,
            "n_pairs": report.n_pairs,
            "mean_similarity": round(report.mean_similarity, 3),
            "most_similar_pair": (
                list(report.most_similar_pair) if report.most_similar_pair else None
            ),
            "clusters": report.clusters,
            "json_out": json_path,
        },
    )


def _run_quality(task: BatchTask, job: BatchJob, library: VoiceLibrary) -> TaskResult:
    del library  # quality needs no voice, only the recording.
    quality = assess_file(job.input_path(task.get("wav")))
    out_path = None
    if task.get("out"):
        out_path = job.output_path(task.get("out"))
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        lines = [
            "# Reference Quality",
            "",
            f"Clip: `{task.get('wav')}`",
            "",
            f"Verdict: **{quality.verdict}** — {quality.describe()}",
            "",
        ]
        if quality.issues:
            lines.append("## Issues")
            lines.append("")
            lines.extend(f"- {issue}" for issue in quality.issues)
            lines.append("")
        if quality.recommendations:
            lines.append("## Recommendations")
            lines.append("")
            lines.extend(f"- {tip}" for tip in quality.recommendations)
            lines.append("")
        with open(out_path, "w", encoding="utf-8") as handle:
            handle.write("\n".join(lines))
    return TaskResult(
        index=task.index,
        kind=task.kind,
        status="ok" if quality.verdict != "poor" else "failed",
        summary=(
            f"quality of {task.get('wav')!r}: {quality.describe()} — "
            f"{'usable as a reference' if quality.verdict != 'poor' else 'too poor to clone from'}"
        ),
        out=out_path,
        measurements={
            "verdict": quality.verdict,
            "duration_s": round(quality.duration_s, 2),
            "voiced_fraction": round(quality.voiced_fraction, 3),
            "snr_db": quality.snr_db,
            "clipping_fraction": round(quality.clipping_fraction, 4),
            "n_issues": len(quality.issues),
        },
        error=(
            ""
            if quality.verdict != "poor"
            else f"reference quality is poor: {quality.describe()}"
        ),
    )


_RUNNERS = {
    "speak": _run_speak,
    "clone": _run_clone,
    "analyze": _run_analyze,
    "evaluate": _run_evaluate,
    "verify": _run_verify,
    "dialogue": _run_dialogue,
    "narrate": _run_narrate,
    "identify": _run_identify,
    "matrix": _run_matrix,
    "quality": _run_quality,
}


def _run_task(task: BatchTask, job: BatchJob, library: VoiceLibrary) -> TaskResult:
    """Run one task, converting expected failures into a failed result."""
    task_started = time.monotonic()
    try:
        result = _RUNNERS[task.kind](task, job, library)
        result.duration_s = time.monotonic() - task_started
    except (AudioError, ValueError, OSError) as exc:
        result = TaskResult(
            index=task.index,
            kind=task.kind,
            status="failed",
            summary=f"{task.kind} failed: {exc}",
            error=str(exc),
            duration_s=time.monotonic() - task_started,
        )
    return result


def _run_sequential(
    job: BatchJob,
    library: VoiceLibrary,
    stop_on_error: bool,
    progress=None,
) -> BatchResult:
    """The historic behaviour: tasks in order, one at a time."""
    started = time.monotonic()
    results: list[TaskResult] = []
    stopped = False
    for task in job.tasks:
        if stopped:
            results.append(TaskResult(index=task.index, kind=task.kind, status="skipped"))
            continue
        result = _run_task(task, job, library)
        if result.status == "failed" and stop_on_error:
            stopped = True
        results.append(result)
        if progress is not None:
            progress(result)
    return BatchResult(results=results, duration_s=time.monotonic() - started)


def _run_parallel(
    job: BatchJob,
    library: VoiceLibrary,
    stop_on_error: bool,
    progress,
    workers: int,
) -> BatchResult:
    """Run independent tasks on a thread pool.

    Tasks are independent by construction (each writes its own output
    file), so they can run concurrently; results are returned in task
    order either way. ``progress`` is called once per finished task,
    in completion order, and may be called from a worker thread. With
    ``stop_on_error``, a failed task stops new tasks from starting
    (they are recorded as ``skipped``); tasks already running are
    left to finish and their results are kept.
    """
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

    started = time.monotonic()
    results: dict[int, TaskResult] = {}
    pending = list(job.tasks)
    stopped = False
    with ThreadPoolExecutor(max_workers=workers) as pool:
        in_flight: dict = {}

        def submit_next() -> None:
            if pending and not stopped:
                task = pending.pop(0)
                in_flight[pool.submit(_run_task, task, job, library)] = task

        for _ in range(min(workers, len(pending))):
            submit_next()
        while in_flight:
            done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            for future in done:
                task = in_flight.pop(future)
                result = future.result()
                results[task.index] = result
                if progress is not None:
                    progress(result)
                if result.status == "failed" and stop_on_error:
                    stopped = True
                submit_next()
        for task in pending:
            results[task.index] = TaskResult(index=task.index, kind=task.kind, status="skipped")
    ordered = [results[task.index] for task in job.tasks]
    return BatchResult(results=ordered, duration_s=time.monotonic() - started)


def run_batch(
    job: BatchJob,
    library: VoiceLibrary,
    stop_on_error: bool = False,
    progress=None,
    workers: int | None = None,
) -> BatchResult:
    """Run every task in ``job``, recording each outcome.

    A task that raises is recorded as ``failed`` (with the error) and
    the batch carries on, unless ``stop_on_error`` is set — then the
    remaining tasks are recorded as ``skipped``. ``progress`` is an
    optional callable called with each finished :class:`TaskResult`.

    ``workers`` (default: the job file's ``workers`` setting, itself
    defaulting to 1) runs independent tasks concurrently on that many
    threads. Results are always returned in task order, so a parallel
    run is indistinguishable from a sequential one except for speed.
    """
    workers = validate_workers(workers) if workers is not None else validate_workers(job.workers)
    if workers == 1:
        return _run_sequential(job, library, stop_on_error, progress)
    return _run_parallel(job, library, stop_on_error, progress, workers)


# --- Reports ---------------------------------------------------------------


def format_report(result: BatchResult) -> str:
    """Render a batch run as a Markdown report."""
    lines = [
        "# Batch report",
        "",
        result.headline(),
        "",
        "| # | Type | Status | Summary |",
        "|---|------|--------|---------|",
    ]
    for item in result.results:
        summary = item.summary or item.error or "—"
        out = f" → `{item.out}`" if item.out else ""
        lines.append(f"| {item.index} | {item.kind} | {item.status} | {summary}{out} |")
    lines.append("")
    return "\n".join(lines)


def write_report(result: BatchResult, path: str) -> str:
    """Write the Markdown report to ``path``; return the path."""
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(format_report(result))
    return path


def write_result_json(result: BatchResult, path: str) -> str:
    """Write the machine-readable result JSON to ``path``; return the path."""
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(result.to_dict(), handle, indent=2)
    return path
