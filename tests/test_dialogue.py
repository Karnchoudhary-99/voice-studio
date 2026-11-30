"""Tests for multi-speaker dialogue: script parsing and rendering."""

import numpy as np
import pytest

from voice_studio.analyze import analyze_reference
from voice_studio.audio import write_wav
from voice_studio.dialogue import (
    DialogueLine,
    parse_dialogue_script,
    render_dialogue,
)
from voice_studio.library import VoiceLibrary
from voice_studio.synth import SPEAKER_A, SPEAKER_B, synthesize_utterance

SR = 16000

SCRIPT = """\
# Two friends on Mars.
[alice] Hello, Bob. Did you see the launch?
[bob:excited] I did! The whole dome was shaking.
[alice] Then we should watch the replay
tonight after dinner.
"""


@pytest.fixture
def library(tmp_path):
    lib = VoiceLibrary(tmp_path / "library")
    for spec, seed, name in [(SPEAKER_A, 1, "alice"), (SPEAKER_B, 1, "bob")]:
        path = tmp_path / f"{name}.wav"
        samples = synthesize_utterance(spec, duration_s=3.0, seed=seed, sample_rate=SR)
        write_wav(str(path), samples, SR)
        lib.add(analyze_reference(str(path), name=name).profile)
    return lib


# --- Parser --------------------------------------------------------------


def test_parse_basic():
    lines = parse_dialogue_script(SCRIPT)
    assert len(lines) == 3
    assert lines[0] == DialogueLine(voice="alice", text="Hello, Bob. Did you see the launch?")
    assert lines[1] == DialogueLine(
        voice="bob", text="I did! The whole dome was shaking.", style="excited"
    )
    # The third turn wraps onto a continuation line.
    assert lines[2].text == "Then we should watch the replay tonight after dinner."


def test_parse_comments_and_blank_lines_ignored():
    lines = parse_dialogue_script("\n# hello\n\n[alice] Hi.\n\n")
    assert lines == [DialogueLine(voice="alice", text="Hi.")]


def test_parse_style_defaults_to_neutral():
    lines = parse_dialogue_script("[bob] Hello.")
    assert lines[0].style == "neutral"


def test_parse_text_before_any_tag_rejected():
    with pytest.raises(ValueError, match="before any"):
        parse_dialogue_script("Hello there.\n[alice] Hi.")


def test_parse_malformed_tag_rejected():
    with pytest.raises(ValueError, match="malformed voice tag"):
        parse_dialogue_script("[alice Hello.")


def test_parse_empty_turn_rejected():
    with pytest.raises(ValueError, match="has no words"):
        parse_dialogue_script("[alice]\n[bob] Hi.")


def test_parse_empty_script_rejected():
    with pytest.raises(ValueError, match="no turns"):
        parse_dialogue_script("# nothing here\n")


def test_parse_non_string_rejected():
    with pytest.raises(TypeError, match="must be a string"):
        parse_dialogue_script(None)  # type: ignore[arg-type]


# --- Renderer ------------------------------------------------------------


def test_render_two_voices(library):
    lines = parse_dialogue_script(SCRIPT)
    result = render_dialogue(lines, library, gap_s=0.4)
    assert result.n_lines == 3
    assert result.n_words >= 15
    assert result.duration_s > 0
    # Turn 1 is Alice (~112 Hz), turn 2 is Bob (~190 Hz): the pitch
    # split proves each turn really used its own voice.
    assert result.lines[0].voice == "alice"
    assert result.lines[1].voice == "bob"
    assert result.lines[0].mean_f0 < 150
    assert result.lines[1].mean_f0 > 160
    assert result.mean_similarity > 0.8
    # Turn 2 starts after turn 1 plus the 0.4 s gap.
    assert result.lines[1].start_s == pytest.approx(result.lines[0].duration_s + 0.4, abs=0.05)


def test_render_gap_and_crossfade_durations(library):
    lines = parse_dialogue_script("[alice] Hello there.\n[bob] Hi Alice.")
    gapped = render_dialogue(lines, library, gap_s=0.5)
    faded = render_dialogue(lines, library, gap_s=0.5, crossfade_ms=200)
    plain = render_dialogue(lines, library, gap_s=0.0)
    # The gap adds 0.5 s; the crossfade overlaps instead of adding it.
    assert gapped.duration_s == pytest.approx(plain.duration_s + 0.5, abs=0.02)
    assert faded.duration_s == pytest.approx(plain.duration_s - 0.2, abs=0.02)
    assert faded.lines[1].start_s < gapped.lines[1].start_s


def test_render_is_deterministic(library):
    lines = parse_dialogue_script("[alice] Hello.\n[bob] Hi.")
    first = render_dialogue(lines, library, seed=7)
    second = render_dialogue(lines, library, seed=7)
    np.testing.assert_array_equal(first.samples, second.samples)


def test_render_unknown_voice_rejected(library):
    lines = parse_dialogue_script("[carol] Hello.")
    with pytest.raises(ValueError, match="not in the library"):
        render_dialogue(lines, library)


def test_render_unknown_style_rejected(library):
    lines = parse_dialogue_script("[alice:robotic] Hello.")
    with pytest.raises(ValueError, match="robotic"):
        render_dialogue(lines, library)


def test_render_negative_gap_rejected(library):
    lines = parse_dialogue_script("[alice] Hello.")
    with pytest.raises(ValueError, match="gap_s"):
        render_dialogue(lines, library, gap_s=-0.1)
    with pytest.raises(ValueError, match="crossfade_ms"):
        render_dialogue(lines, library, crossfade_ms=-10)


def test_render_empty_lines_rejected(library):
    with pytest.raises(ValueError, match="at least one turn"):
        render_dialogue([], library)


def test_result_describe_and_dict(library):
    result = render_dialogue(parse_dialogue_script("[alice] Hello.\n[bob] Hi."), library)
    text = result.describe()
    assert "2 turns" in text and "alice" in text and "bob" in text
    data = result.to_dict()
    assert data["n_lines"] == 2
    assert len(data["lines"]) == 2
    assert data["lines"][0]["voice"] == "alice"
    assert data["lines"][1]["start_s"] > data["lines"][0]["start_s"]


# --- CLI -----------------------------------------------------------------


def test_cli_dialogue_ok(tmp_path, library, capsys):
    script = tmp_path / "chat.txt"
    script.write_text("[alice] Hello, Bob.\n[bob] Hi, Alice.\n", encoding="utf-8")
    out = tmp_path / "dialogue.wav"
    from voice_studio.cli import main

    assert (
        main(["--library", str(tmp_path / "library"), "dialogue", str(script), "--out", str(out)])
        == 0
    )
    assert out.exists() and out.stat().st_size > 0
    captured = capsys.readouterr().out
    assert "2 turns" in captured
    assert "[alice]" in captured and "[bob]" in captured


def test_cli_dialogue_json(tmp_path, library, capsys):
    script = tmp_path / "chat.txt"
    script.write_text("[alice] Hello.\n[bob] Hi.\n", encoding="utf-8")
    from voice_studio.cli import main

    assert (
        main(
            [
                "--library",
                str(tmp_path / "library"),
                "dialogue",
                str(script),
                "--out",
                str(tmp_path / "d.wav"),
                "--json",
            ]
        )
        == 0
    )
    captured = capsys.readouterr().out
    assert '"n_lines": 2' in captured
    assert '"voice": "bob"' in captured


def test_cli_dialogue_unknown_voice(tmp_path, library):
    script = tmp_path / "chat.txt"
    script.write_text("[carol] Hello.\n", encoding="utf-8")
    from voice_studio.cli import main

    assert (
        main(
            [
                "--library",
                str(tmp_path / "library"),
                "dialogue",
                str(script),
                "--out",
                str(tmp_path / "d.wav"),
            ]
        )
        == 2
    )


def test_cli_dialogue_missing_script(tmp_path, library):
    from voice_studio.cli import main

    assert (
        main(
            [
                "--library",
                str(tmp_path / "library"),
                "dialogue",
                str(tmp_path / "nope.txt"),
                "--out",
                str(tmp_path / "d.wav"),
            ]
        )
        == 2
    )
