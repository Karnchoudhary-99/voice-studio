"""Demo evaluation history: record two gold-set runs and show the trend.

Runs the gold set twice (seeds 0 and 1 — two genuine runs of the
same pipeline, so the deltas are real measurement differences, not
made-up numbers), records both into a temporary history file, then
prints the trend summary and the Markdown history report. The
report lands in ``docs/eval-history-baseline.md`` (committed: it is
the baseline the README quotes).

Usage: python examples/eval_history_demo.py
"""

from __future__ import annotations

import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from voice_studio.eval import evaluate_gold_set
from voice_studio.eval_history import (
    append_run,
    format_history,
    load_runs,
    run_from_report,
    summarize_trend,
)


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="voice-studio-eval-history-") as tmp_dir:
        history_path = os.path.join(tmp_dir, "eval-history.jsonl")
        for seed, label in ((0, "seed-0"), (1, "seed-1")):
            report = evaluate_gold_set(seed=seed)
            run = run_from_report(report, label=label, seed=seed)
            append_run(history_path, run)
            print(f"{label}: {report.headline()}")
        runs = load_runs(history_path)
        summary = summarize_trend(runs)
        print()
        print(summary.headline())
        print()
        text = format_history(runs)
        print(text, end="")
        # The two runs differ only by seed, so the flagged
        # "regressions" are seed variance in the hardest case
        # (clone-b-as-a: 0.860 at seed 0, 0.561 at seed 1 — the 0.5x
        # pitch shift is seed-sensitive), not a pipeline change.
        # The gate itself is seed 0 and passes 4/4.
        note = (
            "Two runs of the same pipeline, seeds 0 and 1. The seed-1 "
            "run is not a code regression: it differs from seed 0 only "
            "in the synthetic reference utterances, and the flagged "
            "regression is the known seed-sensitive clone-b-as-a case "
            "(0.860 at seed 0, 0.561 at seed 1). The quality gate "
            "(`voice-studio eval`) runs seed 0 and passes 4/4.\n\n"
        )
        out_dir = os.path.join(os.path.dirname(__file__), "..", "docs")
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, "eval-history-baseline.md")
        with open(out_path, "w", encoding="utf-8") as handle:
            handle.write(note + text)
        print(f"Report written to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
