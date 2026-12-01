"""Evaluation history: record gold-set runs over time and spot regressions.

The gold-set gate in ``eval.py`` answers "is the cloning quality good
right now?" — this module answers "is it getting better or worse?".
Every recorded run is one JSON line (timestamp, label, headline
metrics, per-case scores) in ``~/.voice-studio/eval-history.jsonl``,
so the history is a plain text log a user can read, grep, or delete
without the studio. ``eval --record`` appends the run it just made;
``eval-history`` prints the trend and calls out regressions: a mean
similarity or overall-score drop past the thresholds below, a pitch
error that grew, or a case that used to pass and now fails.

The thresholds are deliberately small — a 0.02 similarity drop is
already a real change on a 4-case deterministic set, not noise — so
a regression warning means "look at this", not "the gate failed".
The gate itself (``eval`` exit code) is unchanged: history never
turns a passing run into a failure.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from voice_studio.eval import GoldSetReport

# A mean-similarity or mean-overall drop bigger than this counts as a
# regression: on the deterministic 4-case gold set a 0.02 move is a
# real change in the pipeline, not measurement noise.
SIMILARITY_REGRESSION = 0.02
OVERALL_REGRESSION = 0.02
# Mean pitch error growing by half a semitone or more is a regression.
PITCH_REGRESSION_SEMITONES = 0.5
# A single case losing more than this much similarity is a regression
# even when the headline mean still looks fine.
CASE_SIMILARITY_REGRESSION = 0.05


def default_history_path() -> Path:
    """Default history location, honouring ``VOICE_STUDIO_EVAL_HISTORY``."""
    override = os.environ.get("VOICE_STUDIO_EVAL_HISTORY")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".voice-studio" / "eval-history.jsonl"


@dataclass
class CaseRun:
    """One gold-set case as recorded in a history entry."""

    similarity: float
    pitch_error_semitones: float
    overall_score: float
    passed: bool

    def to_dict(self) -> dict:
        return {
            "similarity": self.similarity,
            "pitch_error_semitones": self.pitch_error_semitones,
            "overall_score": self.overall_score,
            "passed": self.passed,
        }

    @classmethod
    def from_dict(cls, data: dict) -> CaseRun:
        try:
            return cls(
                similarity=float(data["similarity"]),
                pitch_error_semitones=float(data["pitch_error_semitones"]),
                overall_score=float(data["overall_score"]),
                passed=bool(data["passed"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid case run: {data!r}") from exc


@dataclass
class EvalRun:
    """One recorded gold-set run: headline metrics plus per-case scores."""

    recorded_at: str
    label: str
    seed: int
    n_cases: int
    n_passed: int
    mean_similarity: float
    mean_pitch_error_semitones: float
    mean_overall_score: float
    cases: dict[str, CaseRun] = field(default_factory=dict)

    @property
    def pass_rate(self) -> float:
        return self.n_passed / self.n_cases if self.n_cases else 0.0

    def to_dict(self) -> dict:
        return {
            "recorded_at": self.recorded_at,
            "label": self.label,
            "seed": self.seed,
            "n_cases": self.n_cases,
            "n_passed": self.n_passed,
            "mean_similarity": self.mean_similarity,
            "mean_pitch_error_semitones": self.mean_pitch_error_semitones,
            "mean_overall_score": self.mean_overall_score,
            "cases": {name: case.to_dict() for name, case in self.cases.items()},
        }

    @classmethod
    def from_dict(cls, data: dict) -> EvalRun:
        try:
            cases = {name: CaseRun.from_dict(case) for name, case in data.get("cases", {}).items()}
            return cls(
                recorded_at=str(data["recorded_at"]),
                label=str(data.get("label", "")),
                seed=int(data.get("seed", 0)),
                n_cases=int(data["n_cases"]),
                n_passed=int(data["n_passed"]),
                mean_similarity=float(data["mean_similarity"]),
                mean_pitch_error_semitones=float(data["mean_pitch_error_semitones"]),
                mean_overall_score=float(data["mean_overall_score"]),
                cases=cases,
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid eval run: {data!r}") from exc


def run_from_report(
    report: GoldSetReport, label: str = "", seed: int = 0, recorded_at: str | None = None
) -> EvalRun:
    """Snapshot a gold-set report into a recordable run."""
    return EvalRun(
        recorded_at=recorded_at or datetime.now(UTC).isoformat(),
        label=label,
        seed=seed,
        n_cases=report.n_cases,
        n_passed=report.n_passed,
        mean_similarity=report.mean_similarity,
        mean_pitch_error_semitones=report.mean_pitch_error_semitones,
        mean_overall_score=report.mean_overall_score,
        cases={
            item.case.name: CaseRun(
                similarity=item.evaluation.similarity,
                pitch_error_semitones=item.evaluation.pitch_error_semitones,
                overall_score=item.evaluation.overall_score,
                passed=item.evaluation.passed,
            )
            for item in report.cases
        },
    )


def append_run(path: str | Path, run: EvalRun) -> None:
    """Append one run as a JSON line, creating parent directories."""
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(run.to_dict()) + "\n")


def load_runs(path: str | Path) -> list[EvalRun]:
    """Load every recorded run, oldest first.

    A missing file means no history yet (empty list). Blank lines
    are skipped; a malformed line raises ``ValueError`` naming the
    line, so a corrupt entry is reported instead of silently lost.
    """
    target = Path(path).expanduser()
    if not target.exists():
        return []
    runs = []
    with open(target, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                runs.append(EvalRun.from_dict(json.loads(line)))
            except (json.JSONDecodeError, ValueError) as exc:
                raise ValueError(f"{target} line {line_number}: {exc}") from exc
    return runs


def find_regressions(current: EvalRun, previous: EvalRun) -> list[str]:
    """Human-readable regressions of ``current`` against ``previous``.

    Headline drops past the thresholds, per-case similarity drops,
    and cases that flipped from pass to fail. Improvements are
    never reported: a run that got better has nothing to warn about.
    """
    warnings = []
    similarity_drop = previous.mean_similarity - current.mean_similarity
    if similarity_drop > SIMILARITY_REGRESSION:
        warnings.append(
            f"mean similarity fell {previous.mean_similarity:.3f} -> "
            f"{current.mean_similarity:.3f} (-{similarity_drop:.3f})"
        )
    overall_drop = previous.mean_overall_score - current.mean_overall_score
    if overall_drop > OVERALL_REGRESSION:
        warnings.append(
            f"mean overall score fell {previous.mean_overall_score:.3f} -> "
            f"{current.mean_overall_score:.3f} (-{overall_drop:.3f})"
        )
    pitch_growth = current.mean_pitch_error_semitones - previous.mean_pitch_error_semitones
    if pitch_growth > PITCH_REGRESSION_SEMITONES:
        warnings.append(
            f"mean pitch error grew {previous.mean_pitch_error_semitones:.2f} -> "
            f"{current.mean_pitch_error_semitones:.2f} semitones (+{pitch_growth:.2f})"
        )
    for name, old in previous.cases.items():
        new = current.cases.get(name)
        if new is None:
            continue
        if old.passed and not new.passed:
            warnings.append(f"case {name} flipped pass -> fail")
        elif old.similarity - new.similarity > CASE_SIMILARITY_REGRESSION:
            warnings.append(
                f"case {name} similarity fell {old.similarity:.3f} -> {new.similarity:.3f}"
            )
    return warnings


@dataclass
class TrendSummary:
    """The trend across all recorded runs: first vs last, best, worst."""

    n_runs: int
    first_at: str
    last_at: str
    similarity_delta: float
    overall_delta: float
    pitch_delta_semitones: float
    best_label: str
    best_overall: float
    worst_label: str
    worst_overall: float
    latest_regressions: list[str] = field(default_factory=list)

    def headline(self) -> str:
        direction = (
            "improving"
            if self.overall_delta > 0
            else "declining"
            if self.overall_delta < 0
            else "flat"
        )
        return (
            f"{self.n_runs} recorded runs ({self.first_at} -> {self.last_at}), "
            f"mean overall {direction} by {self.overall_delta:+.3f}, "
            f"best {self.best_overall:.3f} ({self.best_label}), "
            f"worst {self.worst_overall:.3f} ({self.worst_label})"
        )


def summarize_trend(runs: list[EvalRun]) -> TrendSummary:
    """Summarise a run list: first-vs-last deltas, best/worst, regressions.

    Raises ``ValueError`` for an empty list. The latest regressions
    compare the last run against the one before it (empty when there
    is only one run — nothing to compare against yet).
    """
    if not runs:
        raise ValueError("cannot summarise an empty run history")
    first, last = runs[0], runs[-1]
    best = max(runs, key=lambda run: run.mean_overall_score)
    worst = min(runs, key=lambda run: run.mean_overall_score)
    regressions = find_regressions(last, runs[-2]) if len(runs) > 1 else []
    return TrendSummary(
        n_runs=len(runs),
        first_at=first.recorded_at,
        last_at=last.recorded_at,
        similarity_delta=last.mean_similarity - first.mean_similarity,
        overall_delta=last.mean_overall_score - first.mean_overall_score,
        pitch_delta_semitones=(last.mean_pitch_error_semitones - first.mean_pitch_error_semitones),
        best_label=best.label or best.recorded_at,
        best_overall=best.mean_overall_score,
        worst_label=worst.label or worst.recorded_at,
        worst_overall=worst.mean_overall_score,
        latest_regressions=regressions,
    )


def format_history(runs: list[EvalRun]) -> str:
    """Render the recorded runs as Markdown: trend, table, warnings."""
    summary = summarize_trend(runs)
    lines = [
        "# Voice Cloning Studio — evaluation history",
        "",
        summary.headline(),
        "",
        "| recorded at | label | cases | mean similarity | mean pitch error | mean overall |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for run in runs:
        lines.append(
            f"| {run.recorded_at} | {run.label or '—'} | "
            f"{run.n_passed}/{run.n_cases} | {run.mean_similarity:.3f} | "
            f"{run.mean_pitch_error_semitones:.2f} st | {run.mean_overall_score:.3f} |"
        )
    lines.append("")
    if summary.latest_regressions:
        lines.append("## Regressions in the latest run")
        lines.append("")
        for warning in summary.latest_regressions:
            lines.append(f"- {warning}")
    else:
        lines.append("No regressions in the latest run.")
    return "\n".join(lines) + "\n"
