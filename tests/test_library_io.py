"""Tests for library export/import, packs, and the library CLI."""

import json

import pytest

from voice_studio.analyze import analyze_reference
from voice_studio.audio import write_wav
from voice_studio.cli import main
from voice_studio.library import PACK_FORMAT, PACK_VERSION, VoiceLibrary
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


def test_export_import_single_voice(library, alice, tmp_path):
    library.add(alice, tags=["narrator"], notes="exported")
    out = tmp_path / "alice.json"
    library.export("Alice", out)
    other = VoiceLibrary(tmp_path / "other")
    entry = other.import_voice(out)
    assert entry.name == "Alice"
    assert entry.tags == ["narrator"]
    assert entry.notes == "exported"


def test_import_plain_profile_json(library, alice, tmp_path):
    profile_path = tmp_path / "profile.json"
    alice.save(str(profile_path))
    entry = library.import_voice(profile_path)
    assert entry.name == "Alice"
    assert entry.tags == []
    assert library.names() == ["Alice"]


def test_import_duplicate_rejected_without_overwrite(library, alice, tmp_path):
    library.add(alice)
    out = tmp_path / "alice.json"
    library.export("Alice", out)
    with pytest.raises(ValueError, match="already exists"):
        library.import_voice(out)
    entry = library.import_voice(out, overwrite=True)
    assert entry.name == "Alice"
    assert len(library) == 1


def test_pack_round_trip(library, alice, bob, tmp_path):
    library.add(alice, tags=["a"])
    library.add(bob, tags=["b"])
    pack_path = tmp_path / "pack.json"
    library.export_pack(pack_path)
    pack = json.loads(pack_path.read_text(encoding="utf-8"))
    assert pack["format"] == PACK_FORMAT
    assert pack["version"] == PACK_VERSION
    assert len(pack["voices"]) == 2
    other = VoiceLibrary(tmp_path / "other")
    names = other.import_pack(pack_path)
    assert names == ["Alice", "Bob"]
    assert other.get("Bob").tags == ["b"]


def test_pack_rejects_wrong_format(library, tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"format": "other", "version": 1, "voices": []}))
    with pytest.raises(ValueError, match="not a voice-studio pack"):
        library.import_pack(bad)


def test_pack_duplicate_aborts_before_writing(library, alice, bob, tmp_path):
    library.add(alice)
    source = VoiceLibrary(tmp_path / "source")
    source.add(alice)
    source.add(bob)
    pack_path = tmp_path / "pack.json"
    source.export_pack(pack_path)
    with pytest.raises(ValueError, match="already in library"):
        library.import_pack(pack_path)
    assert library.names() == ["Alice"]
    names = library.import_pack(pack_path, overwrite=True)
    assert names == ["Alice", "Bob"]


def test_cli_library_add_list_show_remove(tmp_path, alice, capsys):
    lib = str(tmp_path / "library")
    profile_path = tmp_path / "alice.json"
    alice.save(str(profile_path))
    assert main(["--library", lib, "library", "add", str(profile_path), "--tags", "warm"]) == 0
    assert main(["--library", lib, "library", "list"]) == 0
    out = capsys.readouterr().out
    assert "Alice" in out and "warm" in out
    assert main(["--library", lib, "library", "show", "Alice"]) == 0
    out = capsys.readouterr().out
    assert "Alice" in out and "Tags: warm" in out
    assert main(["--library", lib, "library", "remove", "alice"]) == 0
    assert main(["--library", lib, "library", "list"]) == 0
    assert "No cloned voices yet" in capsys.readouterr().out


def test_cli_library_add_duplicate_fails(tmp_path, alice, capsys):
    lib = str(tmp_path / "library")
    profile_path = tmp_path / "alice.json"
    alice.save(str(profile_path))
    assert main(["--library", lib, "library", "add", str(profile_path)]) == 0
    assert main(["--library", lib, "library", "add", str(profile_path)]) == 2
    assert "already exists" in capsys.readouterr().err


def test_cli_list_voices_flag(tmp_path, alice, capsys):
    lib = str(tmp_path / "library")
    assert main(["--library", lib, "--list-voices"]) == 0
    assert "No cloned voices yet" in capsys.readouterr().out
    profile_path = tmp_path / "alice.json"
    alice.save(str(profile_path))
    assert main(["--library", lib, "library", "add", str(profile_path)]) == 0
    assert main(["--library", lib, "--list-voices"]) == 0
    assert "Alice" in capsys.readouterr().out


def test_cli_library_search_and_similar(tmp_path, alice, bob, capsys):
    lib = str(tmp_path / "library")
    for profile in (alice, bob):
        path = tmp_path / f"{profile.name}.json"
        profile.save(str(path))
        assert main(["--library", lib, "library", "add", str(path)]) == 0
    capsys.readouterr()
    assert main(["--library", lib, "library", "search", "ali"]) == 0
    out = capsys.readouterr().out
    assert "Alice" in out and "Bob" not in out
    other = _profile(tmp_path, SPEAKER_A, seed=7, name="Alice-2")
    other_path = tmp_path / "alice2.json"
    other.save(str(other_path))
    assert main(["--library", lib, "library", "similar", str(other_path)]) == 0
    out = capsys.readouterr().out
    assert "Alice: similarity" in out


def test_cli_library_export_import_pack(tmp_path, alice, bob, capsys):
    lib = str(tmp_path / "library")
    for profile in (alice, bob):
        path = tmp_path / f"{profile.name}.json"
        profile.save(str(path))
        assert main(["--library", lib, "library", "add", str(path)]) == 0
    pack_path = tmp_path / "pack.json"
    assert main(["--library", lib, "library", "export-pack", "--out", str(pack_path)]) == 0
    assert "Exported 2 voice(s)" in capsys.readouterr().out
    other_lib = str(tmp_path / "other")
    assert main(["--library", other_lib, "library", "import-pack", str(pack_path)]) == 0
    assert "Imported 2 voice(s)" in capsys.readouterr().out
    assert main(["--library", other_lib, "library", "list"]) == 0
    out = capsys.readouterr().out
    assert "Alice" in out and "Bob" in out


def test_cli_library_show_missing_voice(tmp_path, capsys):
    assert main(["--library", str(tmp_path / "lib"), "library", "show", "Nobody"]) == 2
    assert "no voice named" in capsys.readouterr().err


def test_cli_library_missing_profile(tmp_path, capsys):
    assert (
        main(["--library", str(tmp_path / "lib"), "library", "add", str(tmp_path / "nope.json")])
        == 2
    )
    assert "cannot load profile" in capsys.readouterr().err
