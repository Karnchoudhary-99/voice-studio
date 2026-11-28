"""Unit tests for the CLI: analyze, compare, and error handling."""

import json

import numpy as np

from voice_studio.audio import write_wav
from voice_studio.cli import main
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
