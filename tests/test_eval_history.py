"""Tests for evaluation history: recording, loading, regressions, trend."""

from __future__ import annotations

import json

import pytest

from voice_studio.eval import evaluate_gold_set
from voice_studio.eval_history import (
    CaseRun,
    EvalRun,
    append_run,
    default_history_path,
    find_regressions,
    format_history,
    load_runs,
    run_from_report,
    summarize_trend,
)


def _run(
    label: str = "",
    similarity: float = 0.90,
    pitch: float = 1.0,
    overall: float = 0.88,
    cases: dict | None = None,
    recorded_at: str = "2026-12-01T00:00:00+00:00",
) -> EvalRun:
    return EvalRun(
        recorded_at=recorded_at,
        label=label,
        seed=0,
        n_cases=4,
        n_passed=4,
        mean_similarity=similarity,
        mean_pitch_error_semitones=pitch,
        mean_overall_score=overall,
        cases=cases
        if cases is not None
        else {
            "clone-a-as-b": CaseRun(0.94, 0.1, 0.95, True),
            "clone-b-as-a": CaseRun(0.86, 0.5, 0.91, True),
        },
    )


def test_run_round_trips_through_dict():
    run = _run(label="v0.1.0")
    restored = EvalRun.from_dict(run.to_dict())
    assert restored == run
    assert restored.pass_rate == 1.0


def test_case_run_from_dict_rejects_bad_data():
    with pytest.raises(ValueError):
        CaseRun.from_dict({"similarity": "not-a-number"})
    with pytest.raises(ValueError):
        EvalRun.from_dict({"recorded_at": "2026-12-01"})


def test_run_from_real_gold_set_report():
    run = run_from_report(evaluate_gold_set(seed=0), label="gold")
    assert run.n_cases == 4
    assert run.n_passed == 4
    assert run.label == "gold"
    assert set(run.cases) == {
        "clone-a-as-b",
        "clone-b-as-a",
        "speak-b-statement",
        "speak-a-question",
    }
    assert run.mean_similarity == pytest.approx(0.907, abs=0.001)


def test_append_and_load_round_trip(tmp_path):
    path = tmp_path / "history.jsonl"
    assert load_runs(path) == []
    append_run(path, _run(label="first", recorded_at="2026-12-01T00:00:00+00:00"))
    append_run(path, _run(label="second", recorded_at="2026-12-01T01:00:00+00:00"))
    runs = load_runs(path)
    assert [run.label for run in runs] == ["first", "second"]
    assert runs[0].mean_similarity == pytest.approx(0.90)


def test_load_runs_skips_blank_lines_and_reports_bad_lines(tmp_path):
    path = tmp_path / "history.jsonl"
    path.write_text("\n" + json.dumps(_run(label="ok").to_dict()) + "\n\n", encoding="utf-8")
    assert [run.label for run in load_runs(path)] == ["ok"]
    path.write_text('{"not": "a run"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        load_runs(path)


def test_default_history_path_uses_home(monkeypatch, tmp_path):
    monkeypatch.delenv("VOICE_STUDIO_EVAL_HISTORY", raising=False)
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    assert default_history_path() == tmp_path / ".voice-studio" / "eval-history.jsonl"


def test_default_history_path_honours_env(monkeypatch, tmp_path):
    monkeypatch.setenv("VOICE_STUDIO_EVAL_HISTORY", str(tmp_path / "custom.jsonl"))
    assert default_history_path() == tmp_path / "custom.jsonl"


def test_find_regressions_flags_headline_drops():
    old = _run(similarity=0.90, pitch=1.0, overall=0.88)
    new = _run(similarity=0.87, pitch=1.0, overall=0.85)
    warnings = find_regressions(new, old)
    assert any("similarity fell 0.900 -> 0.870" in w for w in warnings)
    assert any("overall score fell 0.880 -> 0.850" in w for w in warnings)


def test_find_regressions_flags_pitch_growth_and_case_flip():
    old = _run(similarity=0.90, pitch=1.0, overall=0.88)
    new = _run(
        similarity=0.89,
        pitch=1.8,
        overall=0.87,
        cases={"clone-a-as-b": CaseRun(0.94, 0.1, 0.95, True)},
    )
    new.cases["clone-b-as-a"] = CaseRun(0.70, 0.5, 0.60, False)
    warnings = find_regressions(new, old)
    assert any("pitch error grew" in w for w in warnings)
    assert any("clone-b-as-a flipped pass -> fail" in w for w in warnings)


def test_find_regressions_ignores_small_moves_and_improvements():
    old = _run(similarity=0.90, pitch=1.0, overall=0.88)
    assert find_regressions(_run(similarity=0.895, pitch=1.1, overall=0.875), old) == []
    assert find_regressions(_run(similarity=0.93, pitch=0.5, overall=0.91), old) == []


def test_summarize_trend_deltas_and_best_worst():
    runs = [
        _run(label="a", similarity=0.88, overall=0.85, recorded_at="2026-11-30T00:00:00+00:00"),
        _run(label="b", similarity=0.90, overall=0.88, recorded_at="2026-12-01T00:00:00+00:00"),
    ]
    summary = summarize_trend(runs)
    assert summary.n_runs == 2
    assert summary.similarity_delta == pytest.approx(0.02)
    assert summary.overall_delta == pytest.approx(0.03)
    assert summary.best_label == "b"
    assert summary.worst_label == "a"
    assert summary.latest_regressions == []
    assert "improving" in summary.headline()


def test_summarize_trend_rejects_empty_history():
    with pytest.raises(ValueError):
        summarize_trend([])


def test_format_history_renders_table_and_warnings():
    runs = [
        _run(label="a", similarity=0.90, overall=0.88, recorded_at="2026-11-30T00:00:00+00:00"),
        _run(label="b", similarity=0.86, overall=0.84, recorded_at="2026-12-01T00:00:00+00:00"),
    ]
    text = format_history(runs)
    assert "| a | 4/4 | 0.900 |" in text
    assert "| b | 4/4 | 0.860 |" in text
    assert "Regressions in the latest run" in text
    assert "similarity fell" in text


def test_format_history_single_run_reports_no_regressions():
    assert "No regressions in the latest run." in format_history([_run(label="only")])
