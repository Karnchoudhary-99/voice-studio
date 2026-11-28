"""Tests for voice management: rename, tags, duplicates, stats, --voice."""

import pytest

from voice_studio.analyze import analyze_reference
from voice_studio.audio import write_wav
from voice_studio.cli import main
from voice_studio.library import VoiceLibrary
from voice_studio.synth import SPEAKER_A, SPEAKER_B, synthesize_utterance

SR = 16000


def _profile(tmp_path, spec, seed, name):
    path = tmp_path / f"{name}.wav"
    samples = synthesize_utterance(spec, duration_s=3.0, seed=seed, sample_rate=SR)
    write_wav(str(path), samples, SR)
    return analyze_reference(str(path), name=name).profile


@pytest.fixture
def library(tmp_path):
    return VoiceLibrary(tmp_path / "library")


@pytest.fixture
def alice(tmp_path):
    return _profile(tmp_path, SPEAKER_A, seed=1, name="Alice")


@pytest.fixture
def bob(tmp_path):
    return _profile(tmp_path, SPEAKER_B, seed=1, name="Bob")


def test_rename_moves_file_and_keeps_data(library, alice):
    library.add(alice, tags=["narrator"], notes="keep me")
    renamed = library.rename("Alice", "Alicia")
    assert renamed.name == "Alicia"
    assert renamed.tags == ["narrator"]
    assert renamed.notes == "keep me"
    assert library.names() == ["Alicia"]
    with pytest.raises(KeyError):
        library.get("Alice")


def test_rename_rejects_taken_and_empty_names(library, alice, bob):
    library.add(alice)
    library.add(bob)
    with pytest.raises(ValueError, match="already exists"):
        library.rename("Alice", "bob")
    with pytest.raises(ValueError, match="must not be empty"):
        library.rename("Alice", "   ")
    with pytest.raises(KeyError):
        library.rename("Nobody", "Someone")


def test_rename_to_same_name_case_change(library, alice):
    library.add(alice)
    renamed = library.rename("Alice", "ALICE")
    assert renamed.name == "ALICE"
    assert library.names() == ["ALICE"]


def test_tag_and_untag(library, alice):
    library.add(alice, tags=["warm"])
    entry = library.tag("Alice", "narrator", "warm", "  ")
    assert entry.tags == ["warm", "narrator"]
    entry = library.untag("Alice", "warm", "missing")
    assert entry.tags == ["narrator"]
    assert library.get("Alice").tags == ["narrator"]


def test_find_duplicates_flags_same_speaker(library, alice, tmp_path):
    library.add(alice)
    twin = _profile(tmp_path, SPEAKER_A, seed=2, name="Alice-2")
    library.add(twin)
    pairs = library.find_duplicates(threshold=0.9)
    assert len(pairs) == 1
    assert pairs[0][0] == "Alice" and pairs[0][1] == "Alice-2"
    assert pairs[0][2] > 0.9


def test_find_duplicates_ignores_different_speakers(library, alice, bob):
    library.add(alice)
    library.add(bob)
    assert library.find_duplicates(threshold=0.9) == []


def test_stats_and_describe(library, alice, bob):
    library.add(alice, tags=["narrator"])
    library.add(bob, tags=["narrator", "announcer"])
    stats = library.stats()
    assert stats["count"] == 2
    assert stats["mean_f0_min"] == pytest.approx(112, abs=15)
    assert stats["mean_f0_max"] == pytest.approx(190, abs=15)
    assert stats["total_reference_s"] == pytest.approx(6.0, abs=0.5)
    assert stats["tags"] == {"announcer": 1, "narrator": 2}
    text = library.describe_stats()
    assert "2 voice(s)" in text and "narrator (2)" in text


def test_stats_empty_library(library):
    assert library.stats()["count"] == 0
    assert library.describe_stats() == "Library is empty."


def test_cli_rename_tag_duplicates_stats(tmp_path, alice, bob, capsys):
    lib = str(tmp_path / "library")
    for profile in (alice, bob):
        path = tmp_path / f"{profile.name}.json"
        profile.save(str(path))
        assert main(["--library", lib, "library", "add", str(path)]) == 0
    capsys.readouterr()
    assert main(["--library", lib, "library", "rename", "Alice", "Alicia"]) == 0
    assert "Renamed voice 'Alice' to 'Alicia'" in capsys.readouterr().out
    assert main(["--library", lib, "library", "tag", "Alicia", "lead"]) == 0
    assert "lead" in capsys.readouterr().out
    assert main(["--library", lib, "library", "stats"]) == 0
    assert "2 voice(s)" in capsys.readouterr().out
    assert main(["--library", lib, "library", "duplicates"]) == 0
    assert "No voice pairs" in capsys.readouterr().out


def test_cli_voice_flag_speaks_from_library(tmp_path, alice, capsys):
    lib = str(tmp_path / "library")
    profile_path = tmp_path / "alice.json"
    alice.save(str(profile_path))
    assert main(["--library", lib, "library", "add", str(profile_path)]) == 0
    out_path = tmp_path / "spoken.wav"
    assert (
        main(
            [
                "--library",
                lib,
                "speak",
                "--voice",
                "Alice",
                "Hello world, can you hear me?",
                "--out",
                str(out_path),
            ]
        )
        == 0
    )
    assert out_path.exists()
    assert "Similarity to reference voice" in capsys.readouterr().out


def test_cli_voice_flag_missing_voice(tmp_path, capsys):
    out_path = tmp_path / "spoken.wav"
    assert (
        main(
            [
                "--library",
                str(tmp_path / "library"),
                "speak",
                "--voice",
                "Nobody",
                "Hello",
                "--out",
                str(out_path),
            ]
        )
        == 2
    )
    assert "no voice named" in capsys.readouterr().err


def test_cli_clone_without_profile_or_voice(tmp_path, capsys):
    wav_path = tmp_path / "base.wav"
    samples = synthesize_utterance(SPEAKER_A, duration_s=1.0, seed=1, sample_rate=SR)
    write_wav(str(wav_path), samples, SR)
    assert main(["clone", str(wav_path), "--out", str(tmp_path / "out.wav")]) == 2
    assert "give a profile file or --voice" in capsys.readouterr().err
