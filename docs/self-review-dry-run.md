# Voice Cloning Studio — self-review dry run (2026-12-01)

A dry run of the completion-flow self-review, on a fresh clone of
`main` at PR #29 (commit `15195e5`). The public flip itself stays
deferred to ~2026-12-03 per the program pace rule (project started
2026-11-28); this record is the pre-flight check, so the flip-day
review is a re-run, not a first look.

## What was checked

- **Fresh clone** to `/tmp/vs-review`, clean `pip install -e ".[dev]"`
  in a new venv (no reliance on the work-dir install).
- **Lint:** `ruff check` exit 0, `ruff format --check` exit 0
  (73 files).
- **Tests:** `pytest -q` — **546 passed, 1 skipped** (547 collected),
  exit 0. Exit code checked directly, not through a pipe.
- **Demos:** `clone_demo`, `speak_demo`, `eval_demo`,
  `narration_demo`, `dialogue_demo`, `webui_demo`, `api_demo` —
  all exit 0.
- **CLI live:** `analyze` (alice, 112 Hz, 298 frames, quality
  excellent / SNR 24 dB), `compare` (a vs b: 0.679, likely
  different voices), `eval --report` exit 0.
- **Eval baseline matches the docs:** 4/4 passed, mean similarity
  0.907, mean pitch error 0.93 semitones, mean overall 0.880 —
  identical to `README.md` and `docs/eval-baseline.md`.
- **No secrets:** grep for keys/tokens/passwords across
  `src/`, `tests/`, `examples/`, `docs/` — none found.
- **No stubs:** no `TODO` / `FIXME` / `XXX` in `src/`, `tests/`,
  `examples/`.
- **LICENSE:** MIT, present. **.gitignore:** sane (build artefacts,
  WAVs, `examples/batch-out/` excluded).
- **Docs numbers:** `docs/architecture.md` says 547 tests — matches
  the 546 passed + 1 skipped collected here. README roadmap fully
  checked.

## Findings

None blocking. One honest measurement noted for the record: the
gold set is seed-sensitive on its hardest case — `clone-b-as-a`
scores 0.860 at seed 0 but 0.561 at seed 1 (the 0.5x pitch shift).
The gate runs seed 0 and passes 4/4; the variance is documented
in `docs/eval-history-baseline.md` and surfaced by the new
eval-history feature (PR #30), not hidden.

## Verdict

Dry run **passed**. Remaining before the flip: re-run this checklist
on flip day (~2026-12-03) and confirm CI green on the final PR.
