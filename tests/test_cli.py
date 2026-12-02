"""Unit tests for the CLI: analyze, compare, and error handling."""

import json

import numpy as np
import pytest

from voice_studio.analyze import analyze_reference
from voice_studio.audio import load_wav, write_wav
from voice_studio.cli import main
from voice_studio.eval_history import EvalRun, append_run, load_runs
from voice_studio.library import VoiceLibrary
from voice_studio.synth import SPEAKER_A, SPEAKER_B, synthesize_utterance

SR = 16000


def _sample_wav(tmp_path, spec, seed, name):
    path = tmp_path / name
    samples = synthesize_utterance(spec, duration_s=3.0, seed=seed, sample_rate=SR)
    write_wav(str(path), samples, SR)
    return str(path)


def test_cli_analyze_text_output(tmp_path, capsys):
    path = _sample_wav(tmp_path, SPEAKER_A, 1, "a1.wav")
    assert main(["analyze", path, "--name", "alice"]) == 0
    out = capsys.readouterr().out
    assert "alice" in out
    assert "Hz" in out
    assert "Frames analysed" in out


def test_cli_analyze_json_and_save(tmp_path, capsys):
    path = _sample_wav(tmp_path, SPEAKER_A, 1, "a1.wav")
    saved = tmp_path / "alice.json"
    assert main(["analyze", path, "--name", "alice", "--json", "--save", str(saved)]) == 0
    out = capsys.readouterr().out
    assert "Profile saved to" in out
    data = json.loads(saved.read_text())
    assert data["name"] == "alice"
    assert len(data["embedding"]["vector"]) == 30
    # The --json flag prints the same profile to stdout.
    printed = json.loads(out[out.index("{") :])
    assert printed["name"] == "alice"


def test_cli_compare_same_voice(tmp_path, capsys):
    a1 = _sample_wav(tmp_path, SPEAKER_A, 1, "a1.wav")
    a2 = _sample_wav(tmp_path, SPEAKER_A, 2, "a2.wav")
    assert main(["compare", a1, a2]) == 0
    out = capsys.readouterr().out
    assert "Similarity:" in out
    assert "same voice" in out


def test_cli_compare_different_voices(tmp_path, capsys):
    a1 = _sample_wav(tmp_path, SPEAKER_A, 1, "a1.wav")
    b1 = _sample_wav(tmp_path, SPEAKER_B, 1, "b1.wav")
    assert main(["compare", a1, b1]) == 0
    out = capsys.readouterr().out
    assert "likely different voices" in out


def test_cli_analyze_missing_file_returns_error(capsys):
    assert main(["analyze", "/nonexistent/nope.wav"]) == 2
    assert "error:" in capsys.readouterr().err


def test_cli_analyze_silence_returns_error(tmp_path, capsys):
    path = tmp_path / "silence.wav"
    write_wav(str(path), np.zeros(SR * 3, dtype=np.float32), SR)
    assert main(["analyze", str(path)]) == 2
    assert "error:" in capsys.readouterr().err


def test_cli_compare_missing_file_returns_error(tmp_path, capsys):
    a1 = _sample_wav(tmp_path, SPEAKER_A, 1, "a1.wav")
    assert main(["compare", a1, "/nonexistent/nope.wav"]) == 2
    assert "error:" in capsys.readouterr().err


def test_cli_clone_writes_cloned_audio(tmp_path, capsys):
    base = _sample_wav(tmp_path, SPEAKER_A, 1, "a1.wav")
    reference = _sample_wav(tmp_path, SPEAKER_B, 1, "b1.wav")
    profile_path = tmp_path / "bob.json"
    assert main(["analyze", reference, "--name", "bob", "--save", str(profile_path)]) == 0
    capsys.readouterr()
    out_path = tmp_path / "cloned.wav"
    assert main(["clone", str(profile_path), base, "--out", str(out_path)]) == 0
    out = capsys.readouterr().out
    assert "Pitch: 111 Hz -> 190 Hz" in out
    assert "Similarity to reference voice:" in out
    assert "Cloned audio written to" in out
    assert out_path.exists()
    assert out_path.stat().st_size > 1000


def test_cli_clone_missing_profile_returns_error(tmp_path, capsys):
    base = _sample_wav(tmp_path, SPEAKER_A, 1, "a1.wav")
    assert main(["clone", "/nonexistent/nope.json", base, "--out", str(tmp_path / "x.wav")]) == 2
    assert "error:" in capsys.readouterr().err


def test_cli_clone_missing_audio_returns_error(tmp_path, capsys):
    reference = _sample_wav(tmp_path, SPEAKER_B, 1, "b1.wav")
    profile_path = tmp_path / "bob.json"
    assert main(["analyze", reference, "--name", "bob", "--save", str(profile_path)]) == 0
    assert (
        main(
            ["clone", str(profile_path), "/nonexistent/nope.wav", "--out", str(tmp_path / "x.wav")]
        )
        == 2
    )
    assert "error:" in capsys.readouterr().err


def test_cli_speak_writes_wav(tmp_path, capsys):
    reference = _sample_wav(tmp_path, SPEAKER_B, 1, "b1.wav")
    profile_path = tmp_path / "bob.json"
    assert main(["analyze", reference, "--name", "bob", "--save", str(profile_path)]) == 0
    capsys.readouterr()
    out_path = tmp_path / "spoken.wav"
    assert (
        main(["speak", str(profile_path), "Hello world, this is a test.", "--out", str(out_path)])
        == 0
    )
    out = capsys.readouterr().out
    assert "Speaking (6 words" in out
    assert "Pitch:" in out
    assert "Similarity to reference voice:" in out
    assert "Spoken audio written to" in out
    assert out_path.exists()
    assert out_path.stat().st_size > 1000


def test_cli_speak_missing_profile_returns_error(tmp_path, capsys):
    assert main(["speak", "/nonexistent/nope.json", "hello", "--out", str(tmp_path / "x.wav")]) == 2
    assert "error:" in capsys.readouterr().err


def test_cli_speak_unspeakable_text_returns_error(tmp_path, capsys):
    reference = _sample_wav(tmp_path, SPEAKER_B, 1, "b1.wav")
    profile_path = tmp_path / "bob.json"
    assert main(["analyze", reference, "--name", "bob", "--save", str(profile_path)]) == 0
    assert main(["speak", str(profile_path), "...", "--out", str(tmp_path / "x.wav")]) == 2
    assert "error:" in capsys.readouterr().err


def _profile_for(tmp_path, spec, seed, name):
    reference = _sample_wav(tmp_path, spec, seed, f"{name}.wav")
    profile_path = tmp_path / f"{name}.json"
    assert main(["analyze", reference, "--name", name, "--save", str(profile_path)]) == 0
    return str(profile_path)


def test_cli_evaluate_same_voice_passes(tmp_path, capsys):
    profile_path = _profile_for(tmp_path, SPEAKER_B, 1, "bob")
    sample = _sample_wav(tmp_path, SPEAKER_B, 2, "b2.wav")
    assert main(["evaluate", profile_path, sample]) == 0
    out = capsys.readouterr().out
    assert "similarity" in out
    assert "Verdict:" in out
    assert "passed" in out


def test_cli_evaluate_cross_voice_fails(tmp_path, capsys):
    profile_path = _profile_for(tmp_path, SPEAKER_B, 1, "bob")
    sample = _sample_wav(tmp_path, SPEAKER_A, 2, "a2.wav")
    assert main(["evaluate", profile_path, sample]) == 1
    out = capsys.readouterr().out
    assert "failed" in out


def test_cli_evaluate_report_writes_markdown(tmp_path, capsys):
    profile_path = _profile_for(tmp_path, SPEAKER_B, 1, "bob")
    sample = _sample_wav(tmp_path, SPEAKER_B, 2, "b2.wav")
    report_path = tmp_path / "eval.md"
    assert main(["evaluate", profile_path, sample, "--report", str(report_path)]) == 0
    text = report_path.read_text()
    assert "evaluation report" in text
    assert "evaluate" in text


def test_cli_evaluate_missing_profile_returns_error(tmp_path, capsys):
    sample = _sample_wav(tmp_path, SPEAKER_B, 1, "b1.wav")
    assert main(["evaluate", "/nonexistent/nope.json", sample]) == 2
    assert "error:" in capsys.readouterr().err


def test_cli_eval_gold_set_passes(capsys):
    assert main(["eval"]) == 0
    out = capsys.readouterr().out
    assert "4/4 cases passed" in out
    assert "clone-a-as-b" in out
    assert "speak-b-statement" in out


def test_cli_eval_report_writes_markdown(tmp_path, capsys):
    report_path = tmp_path / "gold.md"
    assert main(["eval", "--report", str(report_path)]) == 0
    text = report_path.read_text()
    assert "evaluation report" in text
    assert "clone-b-as-a" in text
    assert "Thresholds:" in text


def test_cli_eval_record_appends_run_to_history(tmp_path, capsys):
    history_path = tmp_path / "history.jsonl"
    assert main(["eval", "--record", "--history", str(history_path), "--label", "cli"]) == 0
    out = capsys.readouterr().out
    assert "Run recorded to" in out
    runs = load_runs(history_path)
    assert len(runs) == 1
    assert runs[0].label == "cli"
    assert runs[0].n_passed == 4


def test_cli_eval_record_warns_on_regression(tmp_path, capsys):
    history_path = tmp_path / "history.jsonl"
    # A strong older run first, so the real seed-0 run still counts as
    # an improvement-free comparison only if it drops: the older run
    # is recorded with perfect scores, so the new run must regress.
    old = EvalRun(
        recorded_at="2026-11-30T00:00:00+00:00",
        label="perfect",
        seed=0,
        n_cases=4,
        n_passed=4,
        mean_similarity=0.99,
        mean_pitch_error_semitones=0.1,
        mean_overall_score=0.99,
        cases={},
    )
    append_run(history_path, old)
    assert main(["eval", "--record", "--history", str(history_path)]) == 0
    out = capsys.readouterr().out
    assert "Regressions vs the previous run:" in out
    assert "similarity fell" in out


def test_cli_eval_history_shows_trend_and_json(tmp_path, capsys):
    history_path = tmp_path / "history.jsonl"
    assert main(["eval-history", "--history", str(history_path)]) == 0
    assert "No recorded runs yet" in capsys.readouterr().out
    assert main(["eval", "--record", "--history", str(history_path), "--label", "a"]) == 0
    capsys.readouterr()
    assert main(["eval-history", "--history", str(history_path)]) == 0
    out = capsys.readouterr().out
    assert "1 recorded runs" in out
    assert "| a | 4/4 |" in out
    assert "No regressions in the latest run." in out
    assert main(["eval-history", "--history", str(history_path), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert len(data) == 1
    assert data[0]["label"] == "a"


def test_cli_eval_history_rejects_corrupt_file(tmp_path, capsys):
    history_path = tmp_path / "history.jsonl"
    history_path.write_text('{"not": "a run"}\n', encoding="utf-8")
    assert main(["eval-history", "--history", str(history_path)]) == 2
    assert "error:" in capsys.readouterr().err


def test_cli_analyze_multiple_references(tmp_path, capsys):
    a1 = _sample_wav(tmp_path, SPEAKER_A, 1, "a1.wav")
    a2 = _sample_wav(tmp_path, SPEAKER_A, 2, "a2.wav")
    saved = tmp_path / "alice.json"
    assert main(["analyze", a1, a2, "--name", "alice", "--save", str(saved)]) == 0
    out = capsys.readouterr().out
    assert "2 reference clips" in out
    data = json.loads(saved.read_text())
    assert data["n_references"] == 2
    assert data["duration_s"] == pytest.approx(6.0, abs=0.6)


def test_cli_analyze_denoise_flags(tmp_path, capsys):
    path = _sample_wav(tmp_path, SPEAKER_A, 1, "a1.wav")
    assert main(["analyze", path, "--denoise"]) == 0
    assert main(["analyze", path, "--no-denoise"]) == 0
    a2 = _sample_wav(tmp_path, SPEAKER_A, 2, "a2.wav")
    assert main(["analyze", path, a2, "--no-denoise"]) == 0
    out = capsys.readouterr().out
    assert "2 reference clips" in out


def test_cli_serve_wires_host_port_and_library(monkeypatch, tmp_path):
    from voice_studio.cli import build_parser

    # Bare `serve` leaves host/port unset at the argparse level so the
    # config file can supply them; _serve resolves them to the
    # built-in defaults (127.0.0.1:8000) when nothing is configured.
    args = build_parser().parse_args(["serve"])
    assert args.host is None
    assert args.port is None
    args = build_parser().parse_args(["serve", "--host", "0.0.0.0", "--port", "8123"])
    assert args.host == "0.0.0.0"
    assert args.port == 8123

    seen = {}

    def fake_serve(host, port, library, token=None, rate_limit=120):
        seen["host"] = host
        seen["port"] = port
        seen["library_path"] = str(library.path)
        seen["token"] = token
        seen["rate_limit"] = rate_limit

    monkeypatch.setattr("voice_studio.cli.serve", fake_serve)
    assert main(["--library", str(tmp_path / "lib"), "serve", "--port", "8123"]) == 0
    assert seen == {
        "host": "127.0.0.1",
        "port": 8123,
        "library_path": str(tmp_path / "lib"),
        "token": None,
        "rate_limit": 120,
    }

    # --rate-limit is passed through to the server (0 disables it).
    assert main(["--library", str(tmp_path / "lib"), "serve", "--rate-limit", "5"]) == 0
    assert seen["rate_limit"] == 5
    assert main(["--library", str(tmp_path / "lib"), "serve", "--rate-limit", "0"]) == 0
    assert seen["rate_limit"] == 0

    # A bad --rate-limit value is a usage error, not a server start.
    assert main(["--library", str(tmp_path / "lib"), "serve", "--rate-limit", "-1"]) == 2

    # --token is passed through to the server.
    assert main(["--library", str(tmp_path / "lib"), "serve", "--token", "s3cret"]) == 0
    assert seen["token"] == "s3cret"

    # --token-file is read and passed through (first line, stripped).
    token_file = tmp_path / "token.txt"
    token_file.write_text("  file-token\nsecond line ignored\n")
    assert (
        main(
            [
                "--library",
                str(tmp_path / "lib"),
                "serve",
                "--token-file",
                str(token_file),
            ]
        )
        == 0
    )
    assert seen["token"] == "file-token"

    # A bad VOICE_STUDIO_RATE_LIMIT in the environment is a usage
    # error too (kept last: the env var stays set for the rest of
    # this test, and would break the --token calls above).
    monkeypatch.setenv("VOICE_STUDIO_RATE_LIMIT", "many")
    assert main(["--library", str(tmp_path / "lib"), "serve"]) == 2


def _profile_json(tmp_path, spec, seed, name):
    path = _sample_wav(tmp_path, spec, seed, f"{name}.wav")
    saved = tmp_path / f"{name}.json"
    assert main(["analyze", path, "--name", name, "--save", str(saved)]) == 0
    return str(saved)


def test_cli_verify_accepts_genuine(tmp_path, capsys):
    profile = _profile_json(tmp_path, SPEAKER_A, 1, "alice")
    clip = _sample_wav(tmp_path, SPEAKER_A, 2, "a2.wav")
    assert main(["verify", profile, clip]) == 0
    out = capsys.readouterr().out
    assert "accepted" in out
    assert "similarity" in out


def test_cli_verify_rejects_impostor(tmp_path, capsys):
    profile = _profile_json(tmp_path, SPEAKER_A, 1, "alice")
    clip = _sample_wav(tmp_path, SPEAKER_B, 2, "b2.wav")
    assert main(["verify", profile, clip]) == 1
    out = capsys.readouterr().out
    assert "rejected" in out


def test_cli_verify_threshold_override(tmp_path, capsys):
    profile = _profile_json(tmp_path, SPEAKER_A, 1, "alice")
    clip = _sample_wav(tmp_path, SPEAKER_B, 2, "b2.wav")
    # A low threshold accepts even the impostor clip.
    assert main(["verify", profile, clip, "--threshold", "0.5"]) == 0
    out = capsys.readouterr().out
    assert "accepted" in out


def test_cli_verify_calibrate(tmp_path, capsys):
    assert main(["verify", "--calibrate"]) == 0
    out = capsys.readouterr().out
    assert "EER threshold" in out
    assert "EER 0.0%" in out


def test_cli_verify_needs_clip_or_profile(tmp_path, capsys):
    assert main(["verify"]) == 2
    profile = _profile_json(tmp_path, SPEAKER_A, 1, "alice")
    assert main(["verify", profile]) == 2


def test_cli_morph_saves_blend(tmp_path, capsys):
    profile_a = _profile_json(tmp_path, SPEAKER_A, 1, "alice")
    profile_b = _profile_json(tmp_path, SPEAKER_B, 1, "bob")
    saved = tmp_path / "blend.json"
    assert main(["morph", profile_a, profile_b, "--weight", "0.5", "--save", str(saved)]) == 0
    out = capsys.readouterr().out
    assert "blend" in out
    assert "Blended profile saved to" in out
    data = json.loads(saved.read_text())
    assert data["name"] == "alice-bob-blend"
    assert len(data["embedding"]["vector"]) == 30


def test_cli_morph_speaks_in_blended_voice(tmp_path, capsys):
    profile_a = _profile_json(tmp_path, SPEAKER_A, 1, "alice")
    profile_b = _profile_json(tmp_path, SPEAKER_B, 1, "bob")
    out_path = tmp_path / "blend.wav"
    assert (
        main(
            [
                "morph",
                profile_a,
                profile_b,
                "--speak",
                "Hello blended world.",
                "--out",
                str(out_path),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "Spoken audio written to" in out
    assert out_path.exists()


def test_cli_morph_rejects_bad_weight(tmp_path, capsys):
    profile_a = _profile_json(tmp_path, SPEAKER_A, 1, "alice")
    profile_b = _profile_json(tmp_path, SPEAKER_B, 1, "bob")
    assert main(["morph", profile_a, profile_b, "--weight", "1.5"]) == 2
    err = capsys.readouterr().err
    assert "weight" in err


def test_cli_morph_speak_needs_out(tmp_path, capsys):
    profile_a = _profile_json(tmp_path, SPEAKER_A, 1, "alice")
    profile_b = _profile_json(tmp_path, SPEAKER_B, 1, "bob")
    assert main(["morph", profile_a, profile_b, "--speak", "Hello."]) == 2


def _library_with_voices(tmp_path, specs):
    lib = str(tmp_path / "lib")
    for spec, seed, name in specs:
        profile = _profile_json(tmp_path, spec, seed, name)
        assert main(["--library", lib, "library", "add", profile]) == 0
    return lib


def test_cli_identify_names_speaker(tmp_path, capsys):
    lib = _library_with_voices(tmp_path, [(SPEAKER_A, 1, "alice"), (SPEAKER_B, 1, "bob")])
    clip = _sample_wav(tmp_path, SPEAKER_A, 2, "a2.wav")
    assert main(["--library", lib, "identify", clip]) == 0
    out = capsys.readouterr().out
    assert "Identified as 'alice'" in out
    assert "alice: 0.9" in out


def test_cli_identify_top_limits_ranking(tmp_path, capsys):
    lib = _library_with_voices(tmp_path, [(SPEAKER_A, 1, "alice"), (SPEAKER_B, 1, "bob")])
    capsys.readouterr()  # drain the library setup output
    clip = _sample_wav(tmp_path, SPEAKER_B, 2, "b2.wav")
    assert main(["--library", lib, "identify", clip, "--top", "1"]) == 0
    out = capsys.readouterr().out
    assert "Identified as 'bob'" in out
    assert "alice" not in out


def test_cli_identify_unknown_below_threshold(tmp_path, capsys):
    lib = _library_with_voices(tmp_path, [(SPEAKER_A, 1, "alice"), (SPEAKER_B, 1, "bob")])
    clip = _sample_wav(tmp_path, SPEAKER_A, 2, "a2.wav")
    assert main(["--library", lib, "identify", clip, "--threshold", "0.999"]) == 1
    out = capsys.readouterr().out
    assert "unknown speaker" in out


def test_cli_identify_empty_library_errors(tmp_path, capsys):
    clip = _sample_wav(tmp_path, SPEAKER_A, 2, "a2.wav")
    assert main(["--library", str(tmp_path / "empty-lib"), "identify", clip]) == 2
    err = capsys.readouterr().err
    assert "library is empty" in err


def test_cli_quality_text_output(tmp_path, capsys):
    path = _sample_wav(tmp_path, SPEAKER_A, 1, "a1.wav")
    assert main(["quality", path]) == 0
    out = capsys.readouterr().out
    assert "Reference quality: excellent" in out
    assert "SNR" in out
    assert "3.0s of speech" in out


def test_cli_quality_json_output(tmp_path, capsys):
    path = _sample_wav(tmp_path, SPEAKER_A, 1, "a1.wav")
    assert main(["quality", path, "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["verdict"] == "excellent"
    assert data["issues"] == []


def test_cli_quality_flags_noisy_clip(tmp_path, capsys):
    rng = np.random.default_rng(0)
    clean = synthesize_utterance(SPEAKER_A, duration_s=3.0, seed=1, sample_rate=SR)
    noisy = clean + rng.normal(0, 0.12, len(clean)).astype(np.float32)
    path = tmp_path / "noisy.wav"
    write_wav(str(path), noisy, SR)
    assert main(["quality", str(path)]) == 0
    out = capsys.readouterr().out
    assert "Reference quality: usable" in out
    assert "Issue: " in out
    assert "Tip: " in out


def test_cli_quality_missing_file_returns_error(capsys):
    assert main(["quality", "/nonexistent/nope.wav"]) == 2


def test_cli_vad_text_output(tmp_path, capsys):
    clean = synthesize_utterance(SPEAKER_A, duration_s=2.0, seed=1, sample_rate=SR)
    clip = np.concatenate([np.zeros(SR, dtype=np.float32), clean, np.zeros(SR, dtype=np.float32)])
    path = tmp_path / "padded.wav"
    write_wav(str(path), clip, SR)
    assert main(["vad", str(path)]) == 0
    out = capsys.readouterr().out
    assert "Speech segments: 1 (51% of 4.0s)" in out
    assert "1. 0.99s - 3.02s" in out


def test_cli_vad_json_output(tmp_path, capsys):
    path = _sample_wav(tmp_path, SPEAKER_A, 1, "a1.wav")
    assert main(["vad", path, "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["duration_s"] == pytest.approx(3.0, abs=0.01)
    assert len(data["segments"]) == 1
    assert data["speech_ratio"] == pytest.approx(1.0, abs=0.05)
    assert data["extracted_to"] is None


def test_cli_vad_extract_writes_speech_only(tmp_path, capsys):
    clean = synthesize_utterance(SPEAKER_A, duration_s=2.0, seed=1, sample_rate=SR)
    clip = np.concatenate([np.zeros(SR, dtype=np.float32), clean, np.zeros(SR, dtype=np.float32)])
    path = tmp_path / "padded.wav"
    write_wav(str(path), clip, SR)
    out_path = tmp_path / "speech-only.wav"
    assert main(["vad", str(path), "--extract", str(out_path)]) == 0
    out = capsys.readouterr().out
    assert "Speech-only audio written to" in out
    samples, _ = load_wav(str(out_path))
    assert len(samples) / SR == pytest.approx(2.2, abs=0.15)


def test_cli_vad_missing_file_returns_error(capsys):
    assert main(["vad", "/nonexistent/nope.wav"]) == 2


def test_cli_analyze_prints_quality_and_tips(tmp_path, capsys):
    path = _sample_wav(tmp_path, SPEAKER_A, 1, "a1.wav")
    assert main(["analyze", path, "--name", "alice"]) == 0
    out = capsys.readouterr().out
    assert "Reference quality: excellent" in out


def test_cli_analyze_warns_on_poor_reference(tmp_path, capsys):
    rng = np.random.default_rng(0)
    clean = synthesize_utterance(SPEAKER_A, duration_s=3.0, seed=1, sample_rate=SR)
    noisy = clean + rng.normal(0, 0.12, len(clean)).astype(np.float32)
    path = tmp_path / "noisy.wav"
    write_wav(str(path), noisy, SR)
    assert main(["analyze", str(path), "--name", "alice"]) == 0
    out = capsys.readouterr().out
    assert "Reference quality: usable" in out
    assert "Tip: " in out


def test_cli_analyze_json_includes_quality(tmp_path, capsys):
    path = _sample_wav(tmp_path, SPEAKER_A, 1, "a1.wav")
    assert main(["analyze", path, "--name", "alice", "--json"]) == 0
    out = capsys.readouterr().out
    printed = json.loads(out[out.index("{") :])
    assert printed["quality"]["verdict"] == "excellent"


def test_cli_speak_stream_flag(tmp_path, capsys):
    reference = _sample_wav(tmp_path, SPEAKER_B, 1, "b1.wav")
    profile_path = tmp_path / "bob.json"
    assert main(["analyze", reference, "--name", "bob", "--save", str(profile_path)]) == 0
    capsys.readouterr()
    out_path = tmp_path / "streamed.wav"
    assert (
        main(
            [
                "speak",
                str(profile_path),
                (
                    "Hello world, this is voice cloning on Mars, and the red planet sings in a low voice. "
                    "Can you hear me now, calling from the far side of the crater? "
                    "The dust storm is coming, so we had better finish this broadcast soon, "
                    "before the signal fades completely."
                ),
                "--out",
                str(out_path),
                "--stream",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "chunk 1/2:" in out
    assert "chunk 2/2:" in out
    assert "Streamed in sentence-sized chunks" in out
    assert "Similarity to reference voice:" in out
    assert out_path.exists()
    assert out_path.stat().st_size > 1000


def test_cli_speak_stream_rejects_effects_and_ssml(tmp_path, capsys):
    reference = _sample_wav(tmp_path, SPEAKER_B, 1, "b1.wav")
    profile_path = tmp_path / "bob.json"
    assert main(["analyze", reference, "--name", "bob", "--save", str(profile_path)]) == 0
    capsys.readouterr()
    assert (
        main(
            [
                "speak",
                str(profile_path),
                "Hello world.",
                "--out",
                str(tmp_path / "x.wav"),
                "--stream",
                "--effect",
                "echo",
            ]
        )
        == 2
    )
    assert "cannot be combined with --effect" in capsys.readouterr().err
    assert (
        main(
            [
                "speak",
                str(profile_path),
                "Hello world.",
                "--out",
                str(tmp_path / "x.wav"),
                "--stream",
                "--ssml",
            ]
        )
        == 2
    )
    assert "does not support --ssml" in capsys.readouterr().err


def test_cli_speak_style_flag(tmp_path, capsys):
    reference = _sample_wav(tmp_path, SPEAKER_B, 1, "b1.wav")
    profile_path = tmp_path / "bob.json"
    assert main(["analyze", reference, "--name", "bob", "--save", str(profile_path)]) == 0
    capsys.readouterr()
    out_path = tmp_path / "happy.wav"
    assert (
        main(
            [
                "speak",
                str(profile_path),
                "Hello world, this is a test.",
                "--out",
                str(out_path),
                "--style",
                "happy",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "Style: happy" in out
    assert out_path.exists()


def test_cli_speak_unknown_style_returns_error(tmp_path, capsys):
    reference = _sample_wav(tmp_path, SPEAKER_B, 1, "b1.wav")
    profile_path = tmp_path / "bob.json"
    assert main(["analyze", reference, "--name", "bob", "--save", str(profile_path)]) == 0
    assert (
        main(
            [
                "speak",
                str(profile_path),
                "hello",
                "--out",
                str(tmp_path / "x.wav"),
                "--style",
                "robotic",
            ]
        )
        == 2
    )
    assert "unknown speaking style" in capsys.readouterr().err


def test_cli_styles_lists_styles(capsys):
    assert main(["styles"]) == 0
    out = capsys.readouterr().out
    for name in ("neutral", "happy", "excited", "sad", "angry", "calm"):
        assert name in out


def test_cli_speak_ssml_flag(tmp_path, capsys):
    reference = _sample_wav(tmp_path, SPEAKER_B, 1, "b1.wav")
    profile_path = tmp_path / "bob.json"
    assert main(["analyze", reference, "--name", "bob", "--save", str(profile_path)]) == 0
    capsys.readouterr()
    out_path = tmp_path / "ssml.wav"
    assert (
        main(
            [
                "speak",
                str(profile_path),
                'Wait <break time="500ms"/> now.',
                "--out",
                str(out_path),
                "--ssml",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "SSML markup parsed" in out
    assert out_path.exists()


def test_cli_speak_ssml_bad_markup_returns_error(tmp_path, capsys):
    reference = _sample_wav(tmp_path, SPEAKER_B, 1, "b1.wav")
    profile_path = tmp_path / "bob.json"
    assert main(["analyze", reference, "--name", "bob", "--save", str(profile_path)]) == 0
    assert (
        main(
            [
                "speak",
                str(profile_path),
                "<emphasis>oops</prosody>",
                "--out",
                str(tmp_path / "x.wav"),
                "--ssml",
            ]
        )
        == 2
    )
    assert "mismatched closing tag" in capsys.readouterr().err


def test_cli_lexicon_add_list_remove(tmp_path, capsys):
    store = tmp_path / "lex.json"
    assert main(["lexicon", "--path", str(store), "add", "SQL", "sequel"]) == 0
    assert main(["lexicon", "--path", str(store), "list"]) == 0
    assert "sql -> sequel" in capsys.readouterr().out
    assert main(["lexicon", "--path", str(store), "remove", "sql"]) == 0
    assert main(["lexicon", "--path", str(store), "list"]) == 0
    assert "empty" in capsys.readouterr().out


def test_cli_lexicon_add_invalid_returns_error(tmp_path, capsys):
    store = tmp_path / "lex.json"
    assert main(["lexicon", "--path", str(store), "add", "SQL", "123"]) == 2
    assert "error:" in capsys.readouterr().err


def test_cli_lexicon_export_import_round_trip(tmp_path, capsys):
    store = tmp_path / "lex.json"
    exported = tmp_path / "exported.json"
    assert main(["lexicon", "--path", str(store), "add", "SQL", "sequel"]) == 0
    assert main(["lexicon", "--path", str(store), "export", str(exported)]) == 0
    assert json.loads(exported.read_text())["entries"] == {"sql": "sequel"}
    assert main(["lexicon", "--path", str(store), "remove", "sql"]) == 0
    assert main(["lexicon", "--path", str(store), "import", str(exported)]) == 0
    assert main(["lexicon", "--path", str(store), "list"]) == 0
    assert "sql -> sequel" in capsys.readouterr().out


def test_cli_speak_with_lexicon(tmp_path, capsys):
    wav = _sample_wav(tmp_path, SPEAKER_A, 1, "a1.wav")
    profile = tmp_path / "alice.json"
    assert main(["analyze", wav, "--name", "alice", "--save", str(profile)]) == 0
    lexicon = tmp_path / "lex.json"
    lexicon.write_text(json.dumps({"version": 1, "entries": {"sql": "sequel"}}), encoding="utf-8")
    out = tmp_path / "spoken.wav"
    assert main(["speak", str(profile), "SQL", "--out", str(out), "--lexicon", str(lexicon)]) == 0
    printed = capsys.readouterr().out
    assert "'sequel'" in printed
    assert "lexicon applied (1 entries)" in printed
    assert out.exists()


def test_cli_speak_with_effects(tmp_path, capsys):
    wav = _sample_wav(tmp_path, SPEAKER_A, 1, "a1.wav")
    profile = tmp_path / "alice.json"
    assert main(["analyze", wav, "--name", "alice", "--save", str(profile)]) == 0
    out = tmp_path / "echoed.wav"
    assert (
        main(
            [
                "speak",
                str(profile),
                "Hello Mars.",
                "--out",
                str(out),
                "--effect",
                "echo",
                "--effect",
                "fade",
            ]
        )
        == 0
    )
    printed = capsys.readouterr().out
    assert "Audio effects applied: echo, fade." in printed
    assert out.exists()


def test_cli_speak_bad_effect_returns_error(tmp_path, capsys):
    wav = _sample_wav(tmp_path, SPEAKER_A, 1, "a1.wav")
    profile = tmp_path / "alice.json"
    assert main(["analyze", wav, "--name", "alice", "--save", str(profile)]) == 0
    out = tmp_path / "bad.wav"
    assert main(["speak", str(profile), "Hello.", "--out", str(out), "--effect", "flanger"]) == 2
    assert "error:" in capsys.readouterr().err


# --- narrate ---------------------------------------------------------------


def _narration_library_dir(tmp_path):
    lib_dir = tmp_path / "library"
    lib = VoiceLibrary(lib_dir)
    for spec, seed, name in [(SPEAKER_A, 1, "alice"), (SPEAKER_B, 1, "bob")]:
        path = _sample_wav(tmp_path, spec, seed, f"{name}.wav")
        lib.add(analyze_reference(path, name=name).profile)
    return str(lib_dir)


_NARRATION_DOC = """\
# Mars Log
@voice alice
@style calm

## Chapter One: Arrival
The dome lights came on at dawn. Nobody had slept.

## Chapter Two: The Storm
@voice bob
@style excited
Dust rolled over the ridge like a red tide.
"""


def test_cli_narrate_writes_audio_index_and_srt(tmp_path, capsys):
    lib = _narration_library_dir(tmp_path)
    doc = tmp_path / "log.txt"
    doc.write_text(_NARRATION_DOC, encoding="utf-8")
    out = tmp_path / "narration.wav"
    index = tmp_path / "index.json"
    srt = tmp_path / "captions.srt"
    assert (
        main(
            [
                "--library",
                lib,
                "narrate",
                str(doc),
                "--out",
                str(out),
                "--index",
                str(index),
                "--srt",
                str(srt),
            ]
        )
        == 0
    )
    printed = capsys.readouterr().out
    assert "Narration audio written to" in printed
    assert "Chapter index written to" in printed
    assert "SRT captions written to" in printed
    assert out.exists()
    data = json.loads(index.read_text())
    assert data["title"] == "Mars Log"
    assert data["n_chapters"] == 2
    assert data["chapters"][0]["voice"] == "alice"
    assert data["chapters"][1]["voice"] == "bob"
    entries = [block for block in srt.read_text().strip().split("\n\n") if block]
    assert len(entries) == 3


def test_cli_narrate_json_report(tmp_path, capsys):
    lib = _narration_library_dir(tmp_path)
    doc = tmp_path / "log.txt"
    doc.write_text(_NARRATION_DOC, encoding="utf-8")
    out = tmp_path / "narration.wav"
    assert main(["--library", lib, "narrate", str(doc), "--out", str(out), "--json"]) == 0
    printed = capsys.readouterr().out
    data = json.loads(printed[printed.index("{") : printed.index("Narration audio")])
    assert data["n_chapters"] == 2
    assert data["mean_similarity"] > 0.8


def test_cli_narrate_unknown_voice_returns_error(tmp_path, capsys):
    lib = _narration_library_dir(tmp_path)
    doc = tmp_path / "log.txt"
    doc.write_text("@voice carol\n## One\nHello there.\n", encoding="utf-8")
    out = tmp_path / "narration.wav"
    assert main(["--library", lib, "narrate", str(doc), "--out", str(out)]) == 2
    assert "not in the library" in capsys.readouterr().err


def test_cli_narrate_missing_file_returns_error(tmp_path, capsys):
    lib = _narration_library_dir(tmp_path)
    out = tmp_path / "narration.wav"
    assert main(["--library", lib, "narrate", str(tmp_path / "nope.txt"), "--out", str(out)]) == 2
    assert "cannot read document" in capsys.readouterr().err


def _matrix_library_dir(tmp_path):
    lib_dir = tmp_path / "library"
    lib = VoiceLibrary(lib_dir)
    for spec, seed, name in [
        (SPEAKER_A, 1, "alice"),
        (SPEAKER_A, 5, "alice-twin"),
        (SPEAKER_B, 1, "bob"),
    ]:
        path = _sample_wav(tmp_path, spec, seed, f"{name}.wav")
        lib.add(analyze_reference(path, name=name).profile)
    return str(lib_dir)


def test_cli_matrix_text_report(tmp_path, capsys):
    lib = _matrix_library_dir(tmp_path)
    assert main(["--library", lib, "matrix"]) == 0
    out = capsys.readouterr().out
    assert "# Voice Similarity Matrix" in out
    assert "alice-twin" in out
    assert "## Duplicate clusters" in out
    assert "alice, alice-twin" in out


def test_cli_matrix_json_and_out(tmp_path, capsys):
    lib = _matrix_library_dir(tmp_path)
    assert main(["--library", lib, "matrix", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["voices"] == ["alice", "alice-twin", "bob"]
    assert data["clusters"] == [["alice", "alice-twin"]]
    out_path = tmp_path / "matrix.md"
    assert main(["--library", lib, "matrix", "--out", str(out_path)]) == 0
    assert "Voice Similarity Matrix" in out_path.read_text()
    assert "Report written to" in capsys.readouterr().out


def test_cli_matrix_empty_library(tmp_path, capsys):
    lib_dir = tmp_path / "library"
    VoiceLibrary(lib_dir)
    assert main(["--library", str(lib_dir), "matrix"]) == 0
    assert "library is empty" in capsys.readouterr().out


def test_cli_matrix_bad_threshold_returns_error(tmp_path, capsys):
    lib = _matrix_library_dir(tmp_path)
    assert main(["--library", lib, "matrix", "--threshold", "2.0"]) == 2
    assert "threshold must be in [0, 1]" in capsys.readouterr().err
