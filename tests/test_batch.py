"""Tests for batch processing: job loading, task runs, and CLI."""

import json

import pytest

from voice_studio.analyze import analyze_reference
from voice_studio.audio import load_wav, write_wav
from voice_studio.batch import (
    MAX_WORKERS,
    format_report,
    load_job_file,
    run_batch,
    validate_workers,
    write_report,
    write_result_json,
)
from voice_studio.cli import main
from voice_studio.library import VoiceLibrary
from voice_studio.synth import SPEAKER_A, SPEAKER_B, synthesize_utterance

SR = 16000


def _sample_wav(tmp_path, spec, seed, name):
    path = tmp_path / name
    samples = synthesize_utterance(spec, duration_s=3.0, seed=seed, sample_rate=SR)
    write_wav(str(path), samples, SR)
    return str(path)


@pytest.fixture
def library(tmp_path):
    lib = VoiceLibrary(tmp_path / "library")
    for spec, seed, name in [(SPEAKER_A, 1, "Alice"), (SPEAKER_B, 1, "Bob")]:
        path = _sample_wav(tmp_path, spec, seed, f"{name.lower()}.wav")
        lib.add(analyze_reference(path, name=name).profile)
    return lib


@pytest.fixture
def base_wav(tmp_path):
    return _sample_wav(tmp_path, SPEAKER_A, 2, "base.wav")


def _write_jobs(tmp_path, jobs, **kwargs):
    path = tmp_path / "jobs.json"
    data = {"version": 1, "jobs": jobs}
    data.update(kwargs)
    path.write_text(json.dumps(data), encoding="utf-8")
    return str(path)


# --- Loader --------------------------------------------------------------


def test_load_job_file_ok(tmp_path, base_wav):
    path = _write_jobs(
        tmp_path,
        [
            {"type": "speak", "text": "Hello.", "out": "hello.wav"},
            {"type": "clone", "wav": base_wav, "out": "cloned.wav"},
        ],
        defaults={"voice": "Alice"},
        out_dir="out",
    )
    job = load_job_file(path)
    assert len(job.tasks) == 2
    assert job.tasks[0].kind == "speak"
    assert job.tasks[1].index == 1
    assert job.defaults == {"voice": "Alice"}
    assert job.out_dir == str(tmp_path / "out")
    assert job.input_path("x.wav") == str(tmp_path / "x.wav")
    assert job.output_path("hello.wav") == str(tmp_path / "out" / "hello.wav")


def test_load_job_file_defaults_to_job_dir(tmp_path):
    path = _write_jobs(tmp_path, [{"type": "speak", "text": "Hi.", "out": "hi.wav"}])
    job = load_job_file(path)
    assert job.output_path("hi.wav") == str(tmp_path / "hi.wav")
    assert job.input_path("/abs/x.wav") == "/abs/x.wav"


def test_load_job_file_rejects_unknown_type(tmp_path):
    path = _write_jobs(tmp_path, [{"type": "dance", "out": "x.wav"}])
    with pytest.raises(ValueError, match="job 0.*unknown type 'dance'"):
        load_job_file(path)


def test_load_job_file_rejects_missing_field(tmp_path):
    path = _write_jobs(tmp_path, [{"type": "speak", "out": "x.wav"}])
    with pytest.raises(ValueError, match="job 0 \\(speak\\).*missing.*text"):
        load_job_file(path)


def test_load_job_file_rejects_wrong_version(tmp_path):
    path = _write_jobs(tmp_path, [{"type": "speak", "text": "Hi.", "out": "x.wav"}], version=2)
    with pytest.raises(ValueError, match="unsupported job version 2"):
        load_job_file(path)


def test_load_job_file_rejects_empty_jobs(tmp_path):
    path = _write_jobs(tmp_path, [])
    with pytest.raises(ValueError, match="'jobs' must be a non-empty list"):
        load_job_file(path)


def test_load_job_file_rejects_non_object(tmp_path):
    path = tmp_path / "jobs.json"
    path.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(TypeError, match="must be a JSON object"):
        load_job_file(path)


# --- Runner --------------------------------------------------------------


def test_run_batch_speak(tmp_path, library):
    path = _write_jobs(
        tmp_path,
        [{"type": "speak", "text": "Hello, Mars.", "out": "hello.wav"}],
        defaults={"voice": "Alice"},
        out_dir="out",
    )
    result = run_batch(load_job_file(path), library)
    assert result.passed
    assert result.n_ok == 1
    out = tmp_path / "out" / "hello.wav"
    assert out.exists()
    samples, rate = load_wav(str(out))
    assert rate == SR and len(samples) > SR
    assert result.results[0].measurements["similarity"] > 0.8
    assert "spoke 2 words" in result.results[0].summary


def test_run_batch_clone(tmp_path, library):
    # Same seed as the Alice profile, so the clone is near-identity
    # and similarity stays high (a different seed's utterance of the
    # same speaker only reaches ~0.70 after cloning).
    base_wav = _sample_wav(tmp_path, SPEAKER_A, 1, "base.wav")
    path = _write_jobs(
        tmp_path,
        [{"type": "clone", "wav": base_wav, "out": "cloned.wav"}],
        defaults={"voice": "Alice"},
        out_dir="out",
    )
    result = run_batch(load_job_file(path), library)
    assert result.passed
    assert (tmp_path / "out" / "cloned.wav").exists()
    assert result.results[0].measurements["similarity"] > 0.8
    assert "cloned toward 'Alice'" in result.results[0].summary


def test_run_batch_analyze_single_and_multi(tmp_path, library, base_wav):
    ref2 = _sample_wav(tmp_path, SPEAKER_A, 3, "ref2.wav")
    path = _write_jobs(
        tmp_path,
        [
            {"type": "analyze", "wav": base_wav, "name": "Solo", "out": "solo.json"},
            {"type": "analyze", "wav": [base_wav, ref2], "name": "Duo", "out": "duo.json"},
        ],
        out_dir="out",
    )
    result = run_batch(load_job_file(path), library)
    assert result.passed
    solo = json.loads((tmp_path / "out" / "solo.json").read_text())
    duo = json.loads((tmp_path / "out" / "duo.json").read_text())
    assert solo["name"] == "Solo" and solo["n_references"] == 1
    assert duo["name"] == "Duo" and duo["n_references"] == 2


def test_run_batch_evaluate(tmp_path, library, base_wav):
    path = _write_jobs(
        tmp_path,
        [
            {
                "type": "evaluate",
                "wav": base_wav,
                "out": "eval.md",
            }
        ],
        defaults={"voice": "Alice"},
        out_dir="out",
    )
    result = run_batch(load_job_file(path), library)
    assert result.passed
    assert (tmp_path / "out" / "eval.md").exists()
    assert result.results[0].measurements["passed"] is True


def test_run_batch_failure_continues_and_stop_on_error(tmp_path, library):
    jobs = [
        {"type": "speak", "voice": "Nobody", "text": "Hi.", "out": "a.wav"},
        {"type": "speak", "text": "Hello.", "out": "b.wav"},
    ]
    path = _write_jobs(tmp_path, jobs, defaults={"voice": "Alice"}, out_dir="out")
    result = run_batch(load_job_file(path), library)
    assert not result.passed
    assert result.n_failed == 1 and result.n_ok == 1
    assert "not in the library" in result.results[0].error
    assert (tmp_path / "out" / "b.wav").exists()

    stopped = run_batch(load_job_file(path), library, stop_on_error=True)
    assert stopped.n_failed == 1 and stopped.n_skipped == 1 and stopped.n_ok == 0


def test_run_batch_task_without_voice_fails(tmp_path, library):
    path = _write_jobs(tmp_path, [{"type": "speak", "text": "Hi.", "out": "a.wav"}])
    result = run_batch(load_job_file(path), library)
    assert result.n_failed == 1
    assert "needs a voice" in result.results[0].error


def test_run_batch_progress_callback(tmp_path, library):
    seen = []
    path = _write_jobs(
        tmp_path,
        [{"type": "speak", "text": "Hi.", "out": "a.wav"}],
        defaults={"voice": "Alice"},
    )
    run_batch(load_job_file(path), library, progress=seen.append)
    assert len(seen) == 1 and seen[0].ok


# --- Reports -------------------------------------------------------------


def test_batch_reports(tmp_path, library):
    path = _write_jobs(
        tmp_path,
        [{"type": "speak", "text": "Hi.", "out": "a.wav"}],
        defaults={"voice": "Alice"},
    )
    result = run_batch(load_job_file(path), library)
    text = format_report(result)
    assert "# Batch report" in text
    assert "1/1 tasks ok" in text
    report = tmp_path / "report.md"
    assert write_report(result, str(report)) == str(report)
    assert "speak" in report.read_text()
    data_path = tmp_path / "result.json"
    write_result_json(result, str(data_path))
    data = json.loads(data_path.read_text())
    assert data["ok"] == 1 and data["tasks"][0]["status"] == "ok"


# --- CLI -----------------------------------------------------------------


def test_cli_batch_end_to_end(tmp_path, library, base_wav, capsys):
    lib_dir = tmp_path / "library"
    path = _write_jobs(
        tmp_path,
        [
            {"type": "speak", "text": "Hello.", "out": "hello.wav"},
            {"type": "clone", "wav": base_wav, "out": "cloned.wav"},
        ],
        defaults={"voice": "Alice"},
        out_dir="out",
    )
    report = tmp_path / "report.md"
    result_json = tmp_path / "result.json"
    code = main(
        [
            "--library",
            str(lib_dir),
            "batch",
            path,
            "--report",
            str(report),
            "--result-json",
            str(result_json),
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "Batch: 2/2 tasks ok" in out
    assert "Report written to" in out
    assert (tmp_path / "out" / "hello.wav").exists()
    assert (tmp_path / "out" / "cloned.wav").exists()
    assert json.loads(result_json.read_text())["ok"] == 2


def test_cli_batch_missing_job_file(tmp_path, capsys):
    assert main(["batch", str(tmp_path / "nope.json")]) == 2
    assert "error:" in capsys.readouterr().err


def test_cli_batch_failed_task_exits_1(tmp_path, library, capsys):
    path = _write_jobs(
        tmp_path,
        [{"type": "speak", "voice": "Nobody", "text": "Hi.", "out": "a.wav"}],
    )
    lib_dir = tmp_path / "library"
    assert main(["--library", str(lib_dir), "batch", path]) == 1
    assert "1 failed" in capsys.readouterr().out


def test_run_batch_verify_accepts_genuine(tmp_path, library, base_wav):
    path = _write_jobs(
        tmp_path,
        [{"type": "verify", "wav": base_wav, "out": "verify.md"}],
        defaults={"voice": "Alice"},
        out_dir="out",
    )
    result = run_batch(load_job_file(path), library)
    assert result.passed
    assert result.results[0].measurements["accepted"] is True
    assert result.results[0].measurements["similarity"] > 0.9
    assert "accepted" in (tmp_path / "out" / "verify.md").read_text()


def test_run_batch_verify_rejects_impostor(tmp_path, library):
    impostor = _sample_wav(tmp_path, SPEAKER_B, 2, "impostor.wav")
    path = _write_jobs(
        tmp_path,
        [{"type": "verify", "wav": impostor}],
        defaults={"voice": "Alice"},
        out_dir="out",
    )
    result = run_batch(load_job_file(path), library)
    assert not result.passed
    assert result.n_failed == 1
    assert result.results[0].measurements["accepted"] is False


def test_run_batch_verify_threshold_override(tmp_path, library):
    impostor = _sample_wav(tmp_path, SPEAKER_B, 2, "impostor.wav")
    path = _write_jobs(
        tmp_path,
        [{"type": "verify", "wav": impostor, "threshold": 0.5}],
        defaults={"voice": "Alice"},
        out_dir="out",
    )
    result = run_batch(load_job_file(path), library)
    assert result.passed
    assert result.results[0].measurements["threshold"] == pytest.approx(0.5)


def test_load_job_file_rejects_unknown_verify_field(tmp_path):
    path = _write_jobs(tmp_path, [{"type": "verify"}])
    with pytest.raises(ValueError, match="missing required field"):
        load_job_file(path)


def test_run_batch_speak_with_style(tmp_path, library):
    path = _write_jobs(
        tmp_path,
        [
            {
                "type": "speak",
                "text": "Hello, Mars.",
                "out": "sad.wav",
                "style": "sad",
            }
        ],
        defaults={"voice": "Alice"},
        out_dir="out",
    )
    result = run_batch(load_job_file(path), library)
    assert result.passed
    assert result.results[0].measurements["style"] == "sad"
    assert "sad style" in result.results[0].summary
    plain = _write_jobs(
        tmp_path,
        [{"type": "speak", "text": "Hello, Mars.", "out": "plain.wav"}],
        defaults={"voice": "Alice"},
        out_dir="out",
    )
    plain_result = run_batch(load_job_file(plain), library)
    assert plain_result.passed
    assert (
        result.results[0].measurements["duration_s"]
        > plain_result.results[0].measurements["duration_s"]
    )


def test_batch_speak_non_string_style_is_rejected(tmp_path):
    path = _write_jobs(
        tmp_path,
        [{"type": "speak", "text": "Hi.", "out": "x.wav", "style": 3}],
    )
    with pytest.raises(ValueError, match="speak.*'style' must be a style name string"):
        load_job_file(path)


def test_run_batch_speak_ssml(tmp_path, library):
    path = _write_jobs(
        tmp_path,
        [
            {
                "type": "speak",
                "text": 'Wait <break time="1s"/> now.',
                "ssml": True,
                "out": "ssml.wav",
            }
        ],
        defaults={"voice": "Alice"},
        out_dir="out",
    )
    result = run_batch(load_job_file(path), library)
    assert result.passed
    assert result.n_ok == 1
    assert "SSML" in result.results[0].summary
    samples, _rate = load_wav(str(tmp_path / "out" / "ssml.wav"))
    assert len(samples) > 2 * SR  # the 1s break is in the audio


def test_load_job_file_rejects_non_boolean_ssml(tmp_path):
    path = _write_jobs(
        tmp_path,
        [{"type": "speak", "text": "Hi.", "ssml": "yes", "out": "x.wav"}],
    )
    with pytest.raises(ValueError, match="'ssml' must be a boolean"):
        load_job_file(path)


def test_run_batch_speak_with_lexicon(tmp_path, library):
    path = _write_jobs(
        tmp_path,
        [{"type": "speak", "text": "I know SQL.", "out": "sql.wav", "lexicon": {"sql": "sequel"}}],
        defaults={"voice": "Alice"},
        out_dir="out",
    )
    result = run_batch(load_job_file(path), library)
    assert result.passed
    assert result.n_ok == 1
    # "i know sequel." is three words; without the lexicon it would be two.
    assert "spoke 3 words" in result.results[0].summary
    assert (tmp_path / "out" / "sql.wav").exists()


def test_load_job_file_rejects_bad_speak_lexicon(tmp_path):
    path = _write_jobs(
        tmp_path,
        [{"type": "speak", "text": "Hi.", "out": "x.wav", "lexicon": {"sql": "123"}}],
    )
    with pytest.raises(ValueError, match="'lexicon' is invalid"):
        load_job_file(path)


def test_run_batch_speak_with_effects(tmp_path, library):
    path = _write_jobs(
        tmp_path,
        [{"type": "speak", "text": "Hello, Mars.", "out": "echo.wav", "effects": ["echo"]}],
        defaults={"voice": "Alice"},
        out_dir="out",
    )
    result = run_batch(load_job_file(path), library)
    assert result.passed
    assert result.n_ok == 1
    assert "effects echo" in result.results[0].summary
    samples, rate = load_wav(str(tmp_path / "out" / "echo.wav"))
    assert rate == SR and len(samples) > SR


def test_load_job_file_rejects_bad_speak_effects(tmp_path):
    path = _write_jobs(
        tmp_path,
        [{"type": "speak", "text": "Hi.", "out": "x.wav", "effects": ["flanger"]}],
    )
    with pytest.raises(ValueError, match="'effects' is invalid"):
        load_job_file(path)


# --- Dialogue --------------------------------------------------------------


def test_run_batch_dialogue_inline(tmp_path, library):
    path = _write_jobs(
        tmp_path,
        [
            {
                "type": "dialogue",
                "script": "[Alice] Hello, Bob.\n[Bob] Hi, Alice.",
                "out": "chat.wav",
            }
        ],
        out_dir="out",
    )
    result = run_batch(load_job_file(path), library)
    assert result.passed
    assert result.n_ok == 1
    out = tmp_path / "out" / "chat.wav"
    assert out.exists()
    samples, rate = load_wav(str(out))
    assert rate == SR and len(samples) > SR
    assert result.results[0].measurements["lines"] == 2
    assert result.results[0].measurements["mean_similarity"] > 0.8
    assert "2 turns" in result.results[0].summary


def test_run_batch_dialogue_script_file(tmp_path, library):
    script = tmp_path / "chat.txt"
    script.write_text("[Alice] Hello.\n[Bob:excited] Hi!\n", encoding="utf-8")
    path = _write_jobs(
        tmp_path,
        [{"type": "dialogue", "script_file": "chat.txt", "out": "chat.wav", "crossfade_ms": 100}],
        out_dir="out",
    )
    result = run_batch(load_job_file(path), library)
    assert result.passed
    assert (tmp_path / "out" / "chat.wav").exists()


def test_run_batch_dialogue_unknown_voice_fails_task(tmp_path, library):
    path = _write_jobs(
        tmp_path,
        [{"type": "dialogue", "script": "[Carol] Hello.", "out": "chat.wav"}],
    )
    result = run_batch(load_job_file(path), library)
    assert not result.passed
    assert result.n_failed == 1
    assert "Carol" in result.results[0].error


def test_dialogue_task_needs_exactly_one_script_source(tmp_path):
    with pytest.raises(ValueError, match="exactly one of"):
        load_job_file(_write_jobs(tmp_path, [{"type": "dialogue", "out": "chat.wav"}]))
    with pytest.raises(ValueError, match="exactly one of"):
        load_job_file(
            _write_jobs(
                tmp_path,
                [{"type": "dialogue", "script": "x", "script_file": "y", "out": "chat.wav"}],
            )
        )


def test_dialogue_task_needs_out(tmp_path):
    with pytest.raises(ValueError, match="missing required"):
        load_job_file(_write_jobs(tmp_path, [{"type": "dialogue", "script": "[Alice] Hi."}]))


# --- Narration -------------------------------------------------------------

NARRATION_DOCUMENT = """\
# Mars Log
@voice Alice
@style calm

## Chapter One: Arrival
The dome lights came on at dawn.

## Chapter Two: The Storm
@voice Bob
@style excited
Dust rolled over the ridge like a red tide.
"""


def test_run_batch_narrate_inline(tmp_path, library):
    path = _write_jobs(
        tmp_path,
        [
            {
                "type": "narrate",
                "document": NARRATION_DOCUMENT,
                "out": "log.wav",
                "srt_out": "log.srt",
            }
        ],
        out_dir="out",
    )
    result = run_batch(load_job_file(path), library)
    assert result.passed
    assert result.n_ok == 1
    out = tmp_path / "out" / "log.wav"
    assert out.exists()
    samples, rate = load_wav(str(out))
    assert rate == SR and len(samples) > SR
    assert result.results[0].measurements["chapters"] == 2
    assert result.results[0].measurements["mean_similarity"] > 0.8
    assert result.results[0].measurements["srt"] is True
    srt = (tmp_path / "out" / "log.srt").read_text(encoding="utf-8")
    assert "00:00:00,000 -->" in srt
    assert "the dome lights came on" in srt


def test_run_batch_narrate_document_file(tmp_path, library):
    document = tmp_path / "log.txt"
    document.write_text(NARRATION_DOCUMENT, encoding="utf-8")
    path = _write_jobs(
        tmp_path,
        [{"type": "narrate", "document_file": "log.txt", "out": "log.wav"}],
        out_dir="out",
    )
    result = run_batch(load_job_file(path), library)
    assert result.passed
    assert (tmp_path / "out" / "log.wav").exists()


def test_run_batch_narrate_default_voice_from_defaults(tmp_path, library):
    path = _write_jobs(
        tmp_path,
        [
            {
                "type": "narrate",
                "document": "## No Directive\nThe dome lights came on.",
                "out": "log.wav",
            }
        ],
        out_dir="out",
        defaults={"voice": "Alice"},
    )
    result = run_batch(load_job_file(path), library)
    assert result.passed


def test_run_batch_narrate_unknown_voice_fails_task(tmp_path, library):
    path = _write_jobs(
        tmp_path,
        [
            {
                "type": "narrate",
                "document": "## Only\n@voice Carol\nHello there.",
                "out": "log.wav",
            }
        ],
    )
    result = run_batch(load_job_file(path), library)
    assert not result.passed
    assert result.n_failed == 1
    assert "Carol" in result.results[0].error


def test_narrate_task_needs_exactly_one_document_source(tmp_path):
    with pytest.raises(ValueError, match="exactly one of"):
        load_job_file(_write_jobs(tmp_path, [{"type": "narrate", "out": "log.wav"}]))
    with pytest.raises(ValueError, match="exactly one of"):
        load_job_file(
            _write_jobs(
                tmp_path,
                [
                    {
                        "type": "narrate",
                        "document": "x",
                        "document_file": "y",
                        "out": "log.wav",
                    }
                ],
            )
        )


def test_narrate_task_needs_out(tmp_path):
    with pytest.raises(ValueError, match="missing required"):
        load_job_file(_write_jobs(tmp_path, [{"type": "narrate", "document": NARRATION_DOCUMENT}]))


# --- Parallel execution ----------------------------------------------------


def test_validate_workers_bounds():
    assert validate_workers(1) == 1
    assert validate_workers(MAX_WORKERS) == MAX_WORKERS
    for bad in (0, -1, MAX_WORKERS + 1):
        with pytest.raises(ValueError):
            validate_workers(bad)
    for bad in (2.5, "4", None, True):
        with pytest.raises(TypeError):
            validate_workers(bad)


def test_load_job_file_parses_workers(tmp_path):
    path = _write_jobs(tmp_path, [{"type": "speak", "text": "Hi.", "out": "hi.wav"}], workers=4)
    assert load_job_file(path).workers == 4


def test_load_job_file_workers_defaults_to_one(tmp_path):
    path = _write_jobs(tmp_path, [{"type": "speak", "text": "Hi.", "out": "hi.wav"}])
    assert load_job_file(path).workers == 1


def test_load_job_file_rejects_bad_workers(tmp_path):
    for bad in (0, 17, "4", True):
        path = _write_jobs(
            tmp_path, [{"type": "speak", "text": "Hi.", "out": "hi.wav"}], workers=bad
        )
        with pytest.raises((ValueError, TypeError), match="workers"):
            load_job_file(path)


def _four_speak_jobs():
    return [
        {"type": "speak", "text": "One.", "out": "one.wav"},
        {"type": "speak", "text": "Two words here.", "out": "two.wav"},
        {"type": "speak", "text": "Three words in this one.", "out": "three.wav"},
        {"type": "speak", "text": "Four words make this one longer still.", "out": "four.wav"},
    ]


def test_run_batch_parallel_matches_sequential(tmp_path, library):
    path = _write_jobs(tmp_path, _four_speak_jobs(), defaults={"voice": "Alice"}, out_dir="out")
    sequential = run_batch(load_job_file(path), library, workers=1)
    parallel = run_batch(load_job_file(path), library, workers=4)
    assert sequential.passed and parallel.passed
    assert [r.status for r in parallel.results] == [r.status for r in sequential.results]
    assert [r.index for r in parallel.results] == [0, 1, 2, 3]
    for seq, par in zip(sequential.results, parallel.results):
        assert par.measurements["similarity"] == pytest.approx(seq.measurements["similarity"])
    for name in ("one.wav", "two.wav", "three.wav", "four.wav"):
        assert (tmp_path / "out" / name).exists()


def test_run_batch_parallel_failure_isolated(tmp_path, library):
    jobs = _four_speak_jobs()
    jobs[1] = {"type": "speak", "text": "No such voice.", "voice": "Nobody", "out": "bad.wav"}
    path = _write_jobs(tmp_path, jobs, defaults={"voice": "Alice"}, out_dir="out")
    result = run_batch(load_job_file(path), library, workers=4)
    assert not result.passed
    assert result.n_failed == 1
    assert result.results[1].status == "failed"
    assert [r.status for r in result.results] == ["ok", "failed", "ok", "ok"]
    assert not (tmp_path / "out" / "bad.wav").exists()


def test_run_batch_parallel_stop_on_error_skips_pending(tmp_path, library):
    # Task 0 fails at voice lookup (milliseconds); the long speaks keep
    # workers busy, so the queued tasks never start and are skipped.
    long_text = " ".join(["slow and steady wins the race"] * 12) + "."
    jobs = [
        {"type": "speak", "text": "No such voice.", "voice": "Nobody", "out": "bad.wav"},
        {"type": "speak", "text": long_text, "out": "slow1.wav"},
        {"type": "speak", "text": long_text, "out": "slow2.wav"},
        {"type": "speak", "text": long_text, "out": "slow3.wav"},
    ]
    path = _write_jobs(tmp_path, jobs, defaults={"voice": "Alice"}, out_dir="out")
    result = run_batch(load_job_file(path), library, workers=2, stop_on_error=True)
    assert [r.status for r in result.results] == ["failed", "ok", "skipped", "skipped"]


def test_run_batch_parallel_progress_called_per_task(tmp_path, library):
    path = _write_jobs(tmp_path, _four_speak_jobs(), defaults={"voice": "Alice"}, out_dir="out")
    seen: list[int] = []
    result = run_batch(
        load_job_file(path), library, workers=4, progress=lambda r: seen.append(r.index)
    )
    assert result.passed
    assert sorted(seen) == [0, 1, 2, 3]


def test_cli_batch_workers_flag(tmp_path, library, capsys):
    # The fixture library lives at tmp_path / "library".
    path = _write_jobs(tmp_path, _four_speak_jobs(), defaults={"voice": "Alice"}, out_dir="out")
    code = main(["--library", str(tmp_path / "library"), "batch", path, "--workers", "3"])
    assert code == 0
    assert "4/4 tasks ok" in capsys.readouterr().out


def test_cli_batch_workers_flag_rejects_zero(tmp_path, capsys):
    path = _write_jobs(tmp_path, _four_speak_jobs(), out_dir="out")
    assert main(["batch", path, "--workers", "0"]) == 2
    assert "workers" in capsys.readouterr().err


# --- Identify / matrix / quality tasks -------------------------------------


def test_load_job_file_identify_ok(tmp_path, base_wav):
    path = _write_jobs(
        tmp_path,
        [{"type": "identify", "wav": base_wav, "threshold": 0.9, "top_n": 2, "out": "id.md"}],
        out_dir="out",
    )
    job = load_job_file(path)
    assert job.tasks[0].kind == "identify"
    assert job.tasks[0].get("threshold") == 0.9
    assert job.tasks[0].get("top_n") == 2


def test_load_job_file_identify_rejects_bad_fields(tmp_path, base_wav):
    for bad in [
        {"type": "identify"},  # missing wav
        {"type": "identify", "wav": 42},
        {"type": "identify", "wav": base_wav, "threshold": "high"},
        {"type": "identify", "wav": base_wav, "threshold": 1.5},
        {"type": "identify", "wav": base_wav, "threshold": -0.1},
        {"type": "identify", "wav": base_wav, "top_n": 0},
        {"type": "identify", "wav": base_wav, "top_n": "three"},
        {"type": "identify", "wav": base_wav, "top_n": True},
        {"type": "identify", "wav": base_wav, "out": 7},
    ]:
        with pytest.raises((ValueError, TypeError)):
            load_job_file(_write_jobs(tmp_path, [bad]))


def test_run_batch_identify_ok(tmp_path, library, base_wav):
    # base_wav is speaker A, so Alice must win.
    path = _write_jobs(tmp_path, [{"type": "identify", "wav": base_wav}], out_dir="out")
    result = run_batch(load_job_file(path), library)
    assert result.passed
    item = result.results[0]
    assert item.measurements["best"] == "Alice"
    assert item.measurements["identified"] is True
    assert item.measurements["similarity"] > 0.9
    assert [name for name, _ in item.measurements["ranked"]] == ["Alice", "Bob"]


def test_run_batch_identify_fails_below_threshold(tmp_path, library, base_wav):
    path = _write_jobs(
        tmp_path, [{"type": "identify", "wav": base_wav, "threshold": 0.999}], out_dir="out"
    )
    result = run_batch(load_job_file(path), library)
    assert not result.passed
    assert result.results[0].status == "failed"
    assert "threshold" in result.results[0].error


def test_run_batch_identify_top_n_caps_ranking(tmp_path, library, base_wav):
    path = _write_jobs(
        tmp_path, [{"type": "identify", "wav": base_wav, "top_n": 1}], out_dir="out"
    )
    result = run_batch(load_job_file(path), library)
    assert len(result.results[0].measurements["ranked"]) == 1


def test_run_batch_identify_empty_library(tmp_path, base_wav):
    empty = VoiceLibrary(tmp_path / "empty-library")
    path = _write_jobs(tmp_path, [{"type": "identify", "wav": base_wav}], out_dir="out")
    result = run_batch(load_job_file(path), empty)
    assert result.results[0].status == "failed"
    assert "empty" in result.results[0].summary


def test_run_batch_identify_writes_report(tmp_path, library, base_wav):
    path = _write_jobs(
        tmp_path, [{"type": "identify", "wav": base_wav, "out": "id.md"}], out_dir="out"
    )
    result = run_batch(load_job_file(path), library)
    assert result.passed
    report = (tmp_path / "out" / "id.md").read_text(encoding="utf-8")
    assert "# Identification" in report
    assert "Alice" in report
    assert "Identified as 'Alice'" in report
    assert result.results[0].out == str(tmp_path / "out" / "id.md")


def test_load_job_file_matrix_ok(tmp_path):
    path = _write_jobs(
        tmp_path,
        [{"type": "matrix", "threshold": 0.9, "out": "matrix.md", "json_out": "matrix.json"}],
        out_dir="out",
    )
    assert load_job_file(path).tasks[0].kind == "matrix"


def test_load_job_file_matrix_rejects_bad_fields(tmp_path):
    for bad in [
        {"type": "matrix", "threshold": "high"},
        {"type": "matrix", "threshold": 1.5},
        {"type": "matrix", "out": 7},
        {"type": "matrix", "json_out": 7},
    ]:
        with pytest.raises((ValueError, TypeError)):
            load_job_file(_write_jobs(tmp_path, [bad]))


def test_run_batch_matrix_writes_reports(tmp_path, library):
    path = _write_jobs(
        tmp_path,
        [{"type": "matrix", "out": "matrix.md", "json_out": "matrix.json"}],
        out_dir="out",
    )
    result = run_batch(load_job_file(path), library)
    assert result.passed
    item = result.results[0]
    assert item.measurements["n_voices"] == 2
    assert item.measurements["n_pairs"] == 1
    markdown = (tmp_path / "out" / "matrix.md").read_text(encoding="utf-8")
    assert "# Voice Similarity Matrix" in markdown
    assert "Alice" in markdown and "Bob" in markdown
    data = json.loads((tmp_path / "out" / "matrix.json").read_text(encoding="utf-8"))
    assert data["voices"] == ["Alice", "Bob"]
    assert item.out == str(tmp_path / "out" / "matrix.md")


def test_run_batch_matrix_empty_library(tmp_path):
    empty = VoiceLibrary(tmp_path / "empty-library")
    path = _write_jobs(tmp_path, [{"type": "matrix", "out": "matrix.md"}], out_dir="out")
    result = run_batch(load_job_file(path), empty)
    assert result.passed
    assert result.results[0].measurements["n_voices"] == 0
    assert "empty" in (tmp_path / "out" / "matrix.md").read_text(encoding="utf-8")


def test_load_job_file_quality_ok(tmp_path, base_wav):
    path = _write_jobs(tmp_path, [{"type": "quality", "wav": base_wav, "out": "q.md"}])
    assert load_job_file(path).tasks[0].kind == "quality"


def test_load_job_file_quality_rejects_bad_fields(tmp_path, base_wav):
    for bad in [
        {"type": "quality"},
        {"type": "quality", "wav": 42},
        {"type": "quality", "wav": base_wav, "out": 7},
    ]:
        with pytest.raises((ValueError, TypeError)):
            load_job_file(_write_jobs(tmp_path, [bad]))


def test_run_batch_quality_ok_and_report(tmp_path, library, base_wav):
    path = _write_jobs(tmp_path, [{"type": "quality", "wav": base_wav, "out": "q.md"}])
    result = run_batch(load_job_file(path), library)
    assert result.passed
    item = result.results[0]
    assert item.measurements["verdict"] in ("excellent", "good", "usable")
    report = (tmp_path / "q.md").read_text(encoding="utf-8")
    assert "# Reference Quality" in report
    assert item.measurements["verdict"] in report


def test_run_batch_quality_poor_fails(tmp_path, library, tmp_path_factory):
    from voice_studio.audio import write_wav as _write_wav

    import numpy as np

    silent = tmp_path / "silent.wav"
    _write_wav(str(silent), np.zeros(16000 * 3, dtype=np.float32), 16000)
    path = _write_jobs(tmp_path, [{"type": "quality", "wav": str(silent)}])
    result = run_batch(load_job_file(path), library)
    assert result.results[0].status == "failed"
    assert result.results[0].measurements["verdict"] == "poor"
    assert "poor" in result.results[0].error
