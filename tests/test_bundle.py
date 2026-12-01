"""Tests for portable voice bundles (.voice files)."""

import json
import zipfile

import pytest

from voice_studio.analyze import analyze_reference
from voice_studio.audio import write_wav
from voice_studio.bundle import (
    BUNDLE_FORMAT,
    BUNDLE_VERSION,
    BundleError,
    describe_bundle,
    export_bundle,
    import_bundle,
)
from voice_studio.cli import main
from voice_studio.embedding import cosine_similarity
from voice_studio.library import VoiceLibrary
from voice_studio.synth import SPEAKER_A, SPEAKER_B, synthesize_utterance

SR = 16000


@pytest.fixture
def library(tmp_path):
    lib = VoiceLibrary(tmp_path / "library")
    for spec, seed, name in [(SPEAKER_A, 1, "Alice"), (SPEAKER_B, 1, "Bob")]:
        path = tmp_path / f"{name.lower()}.wav"
        samples = synthesize_utterance(spec, duration_s=3.0, seed=seed, sample_rate=SR)
        write_wav(str(path), samples, SR)
        lib.add(analyze_reference(str(path), name=name).profile, tags=["demo"])
    return lib


def _tamper_bundle(bundle_path, tmp_path, mutate):
    """Rewrite a bundle's profile.json, keeping the original manifest."""
    out = tmp_path / "tampered.voice"
    with zipfile.ZipFile(bundle_path) as source:
        names = source.namelist()
        payloads = {name: source.read(name) for name in names}
    payloads["profile.json"] = mutate(payloads["profile.json"])
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in names:
            archive.writestr(name, payloads[name])
    return str(out)


def test_export_writes_bundle_with_manifest_and_profile(tmp_path, library):
    entry = library.get("Alice")
    path = export_bundle(entry, tmp_path / "alice")
    assert str(path).endswith(".voice")
    assert path.exists()
    with zipfile.ZipFile(path) as archive:
        assert sorted(archive.namelist()) == ["manifest.json", "profile.json"]
        manifest = json.loads(archive.read("manifest.json"))
    assert manifest["format"] == BUNDLE_FORMAT
    assert manifest["version"] == BUNDLE_VERSION
    assert manifest["name"] == "Alice"
    assert manifest["references"] == []
    assert manifest["profile_sha256"]
    assert describe_bundle(path)["name"] == "Alice"


def test_export_includes_reference_wavs(tmp_path, library):
    entry = library.get("Alice")
    ref = tmp_path / "alice.wav"
    path = export_bundle(entry, tmp_path / "alice.voice", references=[ref])
    with zipfile.ZipFile(path) as archive:
        assert "references/alice.wav" in archive.namelist()
        assert archive.read("references/alice.wav") == ref.read_bytes()
        assert describe_bundle(path)["references"] == ["references/alice.wav"]


def test_export_rejects_missing_and_duplicate_references(tmp_path, library):
    entry = library.get("Alice")
    with pytest.raises(BundleError, match="reference not found"):
        export_bundle(entry, tmp_path / "alice.voice", references=[tmp_path / "nope.wav"])
    ref = tmp_path / "alice.wav"
    with pytest.raises(BundleError, match="duplicate reference"):
        export_bundle(entry, tmp_path / "alice.voice", references=[ref, ref])


def test_round_trip_preserves_voice(tmp_path, library):
    entry = library.get("Alice")
    bundle = export_bundle(entry, tmp_path / "alice.voice", references=[tmp_path / "alice.wav"])
    fresh = VoiceLibrary(tmp_path / "fresh")
    imported = import_bundle(bundle, fresh)
    assert imported.name == "Alice"
    assert imported.tags == ["demo"]
    original = entry.profile.embedding
    restored = imported.profile.embedding
    assert cosine_similarity(original, restored) == pytest.approx(1.0)
    assert restored.vector.tolist() == original.vector.tolist()
    assert imported.profile.mean_f0 == entry.profile.mean_f0


def test_import_rejects_duplicate_name_unless_overwrite(tmp_path, library):
    entry = library.get("Alice")
    bundle = export_bundle(entry, tmp_path / "alice.voice")
    with pytest.raises(BundleError, match="already exists"):
        import_bundle(bundle, library)
    replaced = import_bundle(bundle, library, overwrite=True)
    assert replaced.name == "Alice"


def test_import_rejects_non_bundle(tmp_path):
    junk = tmp_path / "junk.voice"
    junk.write_text("this is not a zip", encoding="utf-8")
    with pytest.raises(BundleError, match="not a readable voice bundle"):
        import_bundle(junk, VoiceLibrary(tmp_path / "lib"))


def test_import_rejects_wrong_format_and_version(tmp_path, library):
    entry = library.get("Alice")
    bundle = export_bundle(entry, tmp_path / "alice.voice")
    with zipfile.ZipFile(bundle) as source:
        manifest = json.loads(source.read("manifest.json"))
        profile = source.read("profile.json")
    for key, bad in (("format", "something-else"), ("version", 99)):
        manifest[key] = bad
        bad_bundle = tmp_path / f"bad-{key}.voice"
        with zipfile.ZipFile(bad_bundle, "w") as archive:
            archive.writestr("manifest.json", json.dumps(manifest))
            archive.writestr("profile.json", profile)
        with pytest.raises(BundleError, match="unsupported bundle"):
            import_bundle(bad_bundle, VoiceLibrary(tmp_path / f"lib-{key}"))


def test_import_rejects_tampered_profile(tmp_path, library):
    entry = library.get("Alice")
    bundle = export_bundle(entry, tmp_path / "alice.voice")

    def _rename(data: bytes) -> bytes:
        payload = json.loads(data)
        payload["profile"]["name"] = "Mallory"
        return json.dumps(payload).encode("utf-8")

    tampered = _tamper_bundle(bundle, tmp_path, _rename)
    with pytest.raises(BundleError, match="checksum mismatch"):
        import_bundle(tampered, VoiceLibrary(tmp_path / "lib"))


def test_import_rejects_missing_profile_and_reference(tmp_path, library):
    entry = library.get("Alice")
    bundle = export_bundle(entry, tmp_path / "alice.voice", references=[tmp_path / "alice.wav"])
    with zipfile.ZipFile(bundle) as source:
        manifest = json.loads(source.read("manifest.json"))
        profile = source.read("profile.json")
    no_profile = tmp_path / "no-profile.voice"
    with zipfile.ZipFile(no_profile, "w") as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
    with pytest.raises(BundleError, match="no profile.json"):
        import_bundle(no_profile, VoiceLibrary(tmp_path / "lib-a"))
    no_ref = tmp_path / "no-ref.voice"
    with zipfile.ZipFile(no_ref, "w") as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
        archive.writestr("profile.json", profile)
    with pytest.raises(BundleError, match="missing reference"):
        import_bundle(no_ref, VoiceLibrary(tmp_path / "lib-b"))


def test_cli_bundle_export_and_import(tmp_path, library, capsys):
    lib_dir = str(tmp_path / "library")
    bundle = tmp_path / "alice.voice"
    code = main(
        [
            "--library",
            lib_dir,
            "bundle",
            "export",
            "Alice",
            "--out",
            str(bundle),
            "--reference",
            str(tmp_path / "alice.wav"),
        ]
    )
    assert code == 0
    assert "Exported voice 'Alice'" in capsys.readouterr().out
    fresh_dir = str(tmp_path / "fresh")
    code = main(["--library", fresh_dir, "bundle", "import", str(bundle)])
    assert code == 0
    assert "Imported voice 'Alice'" in capsys.readouterr().out
    assert VoiceLibrary(tmp_path / "fresh").get("Alice").name == "Alice"


def test_cli_bundle_import_rejects_bad_file(tmp_path, capsys):
    junk = tmp_path / "junk.voice"
    junk.write_text("nope", encoding="utf-8")
    assert main(["bundle", "import", str(junk)]) == 2
    assert "error:" in capsys.readouterr().err


def test_cli_bundle_export_unknown_voice(tmp_path, capsys):
    assert main(["bundle", "export", "Nobody", "--out", str(tmp_path / "x.voice")]) == 2
    assert "error:" in capsys.readouterr().err
