"""Demo quality evaluation: run the gold set and print the report.

Scores the whole pipeline — waveform cloning both ways between
the two synthetic speakers and TTS in each voice — and prints the
headline metrics plus a per-case table. The Markdown report lands
in ``docs/eval-baseline.md`` (committed: it is the baseline the
README quotes).

Usage: python examples/eval_demo.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from voice_studio.eval import evaluate_gold_set, format_report


def main() -> int:
    report = evaluate_gold_set(seed=0)
    print(report.headline())
    print()
    for item in report.cases:
        evaluation = item.evaluation
        status = "pass" if evaluation.passed else "FAIL"
        print(f"{item.case.name}: {evaluation.describe()} — {status}")
    out_dir = os.path.join(os.path.dirname(__file__), "..", "docs")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "eval-baseline.md")
    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write(format_report(report))
    print()
    print(f"Report written to {out_path}")
    return 0 if report.pass_rate == 1.0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
