"""Tests for batch import, duplicate pruning, reports, and backups."""

import json
import re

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


def test_import_dir_imports_all_and_skips_junk(library, alice, bob, tmp_path):
    incoming = tmp_path / "incoming"
    incoming.mkdir()
    alice.save(str(incoming / "alice.json"))
    bob.save(str(incoming / "bob.json"))
    (incoming / "notes.txt").write_text("not json", encoding="utf-8")
    (incoming / "broken.json").write_text("{oops", encoding="utf-8")
    result = library.import_dir(incoming)
    assert result["imported"] == ["Alice", "Bob"]
    assert result["skipped"] == ["broken.json"]
    assert library.names() == ["Alice", "Bob"]


def test_import_dir_name_clash_skips_only_that_file(library, alice, tmp_path):
    library.add(alice)
    incoming = tmp_path / "incoming"
    incoming.mkdir()
    alice.save(str(incoming / "alice.json"))
    twin = _profile(tmp_path, SPEAKER_A, seed=2, name="Alice-2")
    twin.save(str(incoming / "alice-2.json"))
    result = library.import_dir(incoming)
    assert result["imported"] == ["Alice-2"]
    assert result["skipped"] == ["alice.json"]


def test_prune_duplicates_keeps_first(library, alice, tmp_path):
    library.add(alice)
    twin = _profile(tmp_path, SPEAKER_A, seed=2, name="Alice-2")
    library.add(twin)
    removed = library.prune_duplicates(threshold=0.9)
    assert removed == ["Alice-2"]
    assert library.names() == ["Alice"]


def test_prune_duplicates_keeps_newest(library, alice, tmp_path):
    library.add(alice)
    twin = _profile(tmp_path, SPEAKER_A, seed=2, name="Alice-2")
    library.add(twin)
    removed = library.prune_duplicates(threshold=0.9, keep="newest")
    assert removed == ["Alice"]
    assert library.names() == ["Alice-2"]


def test_prune_duplicates_rejects_bad_keep(library):
    with pytest.raises(ValueError, match="keep must be"):
        library.prune_duplicates(keep="oldest")


def test_prune_leaves_distinct_voices(library, alice, bob):
    library.add(alice)
    library.add(bob)
    assert library.prune_duplicates(threshold=0.9) == []
    assert len(library) == 2


def test_report_contains_table_and_stats(library, alice, bob):
    library.add(alice, tags=["narrator"])
    library.add(bob, tags=["announcer"])
    report = library.report()
    assert report.startswith("# Voice Library Report")
    assert "| Alice |" in report and "| Bob |" in report
    assert "narrator" in report and "announcer" in report
    assert "2 voice(s)" in report


def test_report_flags_duplicates(library, alice, tmp_path):
    library.add(alice)
    twin = _profile(tmp_path, SPEAKER_A, seed=2, name="Alice-2")
    library.add(twin)
    report = library.report()
    assert "## Possible duplicates" in report
    assert "Alice ~ Alice-2" in report


def test_report_empty_library(library):
    report = library.report()
    assert "Library is empty." in report
    assert "Possible duplicates" not in report


def test_backup_writes_timestamped_pack(library, alice, bob, tmp_path):
    library.add(alice)
    library.add(bob)
    backup_dir = tmp_path / "backups"
    path = library.backup(backup_dir)
    assert re.match(r"voice-library-\d{8}-\d{6}\.json", path.name)
    pack = json.loads(path.read_text(encoding="utf-8"))
    assert [voice["profile"]["name"] for voice in pack["voices"]] == ["Alice", "Bob"]


def test_backup_defaults_to_library_parent(library, alice, tmp_path):
    library.add(alice)
    path = library.backup()
    assert path.parent == library.path.parent
    assert path.exists()


def test_cli_import_dir_prune_report_backup(tmp_path, alice, bob, capsys):
    lib = str(tmp_path / "library")
    incoming = tmp_path / "incoming"
    incoming.mkdir()
    for profile in (alice, bob):
        profile.save(str(incoming / f"{profile.name}.json"))
    assert main(["--library", lib, "library", "import-dir", str(incoming)]) == 0
    assert "Imported 2 voice(s)" in capsys.readouterr().out
    assert main(["--library", lib, "library", "prune"]) == 0
    assert "No near-duplicate voices" in capsys.readouterr().out
    assert main(["--library", lib, "library", "report"]) == 0
    out = capsys.readouterr().out
    assert "# Voice Library Report" in out and "| Alice |" in out
    report_path = tmp_path / "report.md"
    assert main(["--library", lib, "library", "report", "--out", str(report_path)]) == 0
    assert report_path.exists()
    backup_dir = tmp_path / "backups"
    assert main(["--library", lib, "library", "backup", "--dir", str(backup_dir)]) == 0
    assert "Backed up 2 voice(s)" in capsys.readouterr().out
    assert len(list(backup_dir.glob("voice-library-*.json"))) == 1
