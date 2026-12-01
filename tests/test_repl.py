"""Tests for the interactive REPL."""

import pytest

from voice_studio.analyze import analyze_reference
from voice_studio.audio import load_wav, write_wav
from voice_studio.cli import main
from voice_studio.library import VoiceLibrary
from voice_studio.repl import ReplSession, run_repl
from voice_studio.synth import SPEAKER_A, SPEAKER_B, synthesize_utterance

SR = 16000


@pytest.fixture
def library(tmp_path):
    lib = VoiceLibrary(tmp_path / "library")
    for spec, seed, name in [(SPEAKER_A, 1, "Alice"), (SPEAKER_B, 1, "Bob")]:
        path = tmp_path / f"{name.lower()}.wav"
        samples = synthesize_utterance(spec, duration_s=3.0, seed=seed, sample_rate=SR)
        write_wav(str(path), samples, SR)
        lib.add(analyze_reference(str(path), name=name).profile)
    return lib


class _ScriptedInput:
    """Feed canned lines to run_repl, then EOF."""

    def __init__(self, lines):
        self.lines = list(lines)

    def __call__(self, prompt):
        if not self.lines:
            raise EOFError
        return self.lines.pop(0)


def _run_session(library, tmp_path, lines):
    out: list[str] = []
    code = run_repl(
        library,
        input_fn=_ScriptedInput(lines),
        output_fn=out.append,
        out_dir=tmp_path / "repl-out",
    )
    return code, "\n".join(out)


def test_repl_lists_and_quits(tmp_path, library):
    code, transcript = _run_session(library, tmp_path, ["list", "quit"])
    assert code == 0
    assert "Voice Cloning Studio" in transcript
    assert "Alice" in transcript and "Bob" in transcript
    assert transcript.rstrip().endswith("Goodbye.")


def test_repl_eof_exits_cleanly(tmp_path, library):
    code, transcript = _run_session(library, tmp_path, ["list"])
    assert code == 0
    assert "Goodbye." in transcript


def test_repl_speak_writes_wav(tmp_path, library):
    code, transcript = _run_session(library, tmp_path, ["speak Alice Hello Mars.", "quit"])
    assert code == 0
    assert "Spoke 2 words in 'Alice'" in transcript
    assert "similarity" in transcript
    out = tmp_path / "repl-out" / "speak-alice-2w.wav"
    assert out.exists()
    samples, rate = load_wav(str(out))
    assert rate == SR and len(samples) > SR


def test_repl_clone_and_compare(tmp_path, library):
    base = tmp_path / "alice.wav"
    code, transcript = _run_session(
        library,
        tmp_path,
        [
            f"clone Bob {base}",
            f"compare {base} {base}",
            f"compare {base} {tmp_path / 'bob.wav'}",
            "quit",
        ],
    )
    assert code == 0
    assert "Cloned" in transcript and "similarity" in transcript
    assert (tmp_path / "repl-out" / "clone-bob.wav").exists()
    assert "likely the same voice" in transcript
    assert "likely different voices" in transcript


def test_repl_analyze_adds_voice(tmp_path, library):
    code, transcript = _run_session(
        library, tmp_path, [f"analyze {tmp_path / 'alice.wav'} Carol", "list", "quit"]
    )
    assert code == 0
    assert "Added voice 'Carol'" in transcript
    assert library.get("Carol").name == "Carol"


def test_repl_errors_do_not_kill_session(tmp_path, library):
    code, transcript = _run_session(
        library,
        tmp_path,
        ["bogus", "speak Nobody Hello", "speak Alice", "list", "quit"],
    )
    assert code == 0
    assert "unknown command 'bogus'" in transcript
    assert "error: no voice named 'Nobody'" in transcript
    assert "usage: speak <voice> <text...>" in transcript
    assert "Alice" in transcript  # the session carried on to `list`


def test_repl_help_lists_commands(tmp_path, library):
    session = ReplSession(library, out_dir=tmp_path / "out")
    text = session.dispatch("help")
    assert "analyze <wav> <name>" in text
    assert "speak <voice> <text...>" in text
    assert "quit" in text


def test_repl_empty_line_is_ignored(tmp_path, library):
    session = ReplSession(library, out_dir=tmp_path / "out")
    assert session.dispatch("") == ""
    assert session.dispatch("   ") == ""


def test_cli_repl_parses(tmp_path, library):
    # --help exits via argparse; a clean parse proves the subcommand is wired.
    with pytest.raises(SystemExit) as exc:
        main(["--library", str(tmp_path / "library"), "repl", "--help"])
    assert exc.value.code == 0
