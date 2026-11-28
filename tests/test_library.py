"""Unit tests for the voice library: storage, search, similarity."""

import pytest

from voice_studio.analyze import analyze_reference
from voice_studio.audio import write_wav
from voice_studio.embedding import cosine_similarity
from voice_studio.library import LibraryEntry, VoiceLibrary, default_library_dir, slugify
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


def test_add_and_get_round_trip(library, alice):
    entry = library.add(alice, tags=["narrator"], notes="test voice")
    assert entry.name == "Alice"
    assert entry.tags == ["narrator"]
    assert entry.notes == "test voice"
    assert entry.added_at
    fetched = library.get("alice")
    assert fetched.profile.name == "Alice"
    assert fetched.tags == ["narrator"]
    assert cosine_similarity(fetched.profile.embedding, alice.embedding) > 0.99


def test_library_creates_directory(tmp_path):
    path = tmp_path / "deep" / "library"
    VoiceLibrary(path)
    assert path.is_dir()


def test_list_voices_sorted_by_name(library, alice, bob, tmp_path):
    carol = _profile(tmp_path, SPEAKER_A, seed=3, name="carol")
    library.add(bob)
    library.add(carol)
    library.add(alice)
    assert library.names() == ["Alice", "Bob", "carol"]
    assert len(library) == 3
    assert "alice" in library
    assert "dave" not in library


def test_add_duplicate_name_rejected(library, alice):
    library.add(alice)
    with pytest.raises(ValueError, match="already exists"):
        library.add(alice)
    twin = _profile(library.path.parent, SPEAKER_A, seed=2, name="ALICE")
    with pytest.raises(ValueError, match="already exists"):
        library.add(twin)


def test_add_overwrite_replaces(library, alice, tmp_path):
    library.add(alice, notes="first")
    replacement = _profile(tmp_path, SPEAKER_A, seed=5, name="Alice")
    entry = library.add(replacement, notes="second", overwrite=True)
    assert entry.notes == "second"
    assert len(library) == 1


def test_add_rejects_empty_name(library, alice):
    alice.name = "   "
    with pytest.raises(ValueError, match="must not be empty"):
        library.add(alice)


def test_slug_collision_rejected(library, alice, tmp_path):
    library.add(alice)
    clash = _profile(tmp_path, SPEAKER_A, seed=2, name="Alice!")
    with pytest.raises(ValueError, match="collides"):
        library.add(clash)


def test_remove_and_missing_errors(library, alice):
    library.add(alice)
    library.remove("ALICE")
    assert len(library) == 0
    with pytest.raises(KeyError, match="no voice named"):
        library.get("Alice")
    with pytest.raises(KeyError, match="no voice named"):
        library.remove("Alice")


def test_search_matches_name_and_tags(library, alice, bob):
    library.add(alice, tags=["narrator", "warm"])
    library.add(bob, tags=["announcer"])
    assert [e.name for e in library.search("ali")] == ["Alice"]
    assert [e.name for e in library.search("NARRATOR")] == ["Alice"]
    assert [e.name for e in library.search("announcer")] == ["Bob"]
    assert library.search("nobody") == []


def test_find_similar_ranks_same_speaker_first(library, alice, bob, tmp_path):
    library.add(alice)
    library.add(bob)
    similar_a = _profile(tmp_path, SPEAKER_A, seed=9, name="Alice-2")
    ranked = library.find_similar(similar_a, top_n=2)
    assert ranked[0][0] == "Alice"
    assert ranked[0][1] > ranked[1][1]
    assert ranked[1][0] == "Bob"


def test_find_similar_excludes_same_name(library, alice):
    library.add(alice)
    assert library.find_similar(alice) == []


def test_library_persists_across_instances(tmp_path, alice):
    path = tmp_path / "library"
    VoiceLibrary(path).add(alice, tags=["kept"])
    reopened = VoiceLibrary(path)
    assert reopened.names() == ["Alice"]
    assert reopened.get("Alice").tags == ["kept"]


def test_corrupt_file_skipped_not_fatal(library, alice, tmp_path):
    library.add(alice)
    (library.path / "broken.json").write_text("{not json", encoding="utf-8")
    assert library.names() == ["Alice"]


def test_entry_round_trip_json(alice):
    entry = LibraryEntry(profile=alice, tags=["x"], notes="n")
    restored = LibraryEntry.from_dict(entry.to_dict())
    assert restored.name == "Alice"
    assert restored.tags == ["x"]
    assert restored.notes == "n"
    assert cosine_similarity(restored.profile.embedding, alice.embedding) > 0.99


def test_slugify():
    assert slugify("Alicia Keys") == "alicia-keys"
    assert slugify("  Bob_2! ") == "bob-2"
    with pytest.raises(ValueError, match="no usable characters"):
        slugify("!!!")


def test_default_library_dir_env(monkeypatch, tmp_path):
    monkeypatch.setenv("VOICE_STUDIO_LIBRARY", str(tmp_path / "custom"))
    assert default_library_dir() == tmp_path / "custom"
    monkeypatch.delenv("VOICE_STUDIO_LIBRARY")
    assert default_library_dir().name == "library"
