"""Tests for the voice similarity matrix: table, neighbours, clusters."""

from __future__ import annotations

import numpy as np
import pytest

from voice_studio.analyze import SpeakerProfile, analyze_reference
from voice_studio.audio import TARGET_SAMPLE_RATE, write_wav
from voice_studio.embedding import SpeakerEmbedding
from voice_studio.library import LibraryEntry, VoiceLibrary
from voice_studio.matrix import (
    build_matrix_from_profiles,
    build_matrix_report,
    find_clusters,
    format_matrix_report,
    nearest_neighbours,
    similarity_matrix,
)
from voice_studio.synth import SPEAKER_A, SPEAKER_B, synthesize_utterance


def _unit_vector(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vector = rng.normal(size=30)
    return vector / np.linalg.norm(vector)


def _embedding(seed: int) -> SpeakerEmbedding:
    return SpeakerEmbedding(
        vector=_unit_vector(seed), mean_f0=150.0, f0_std=10.0, voiced_fraction=0.7
    )


def _profile(name: str, seed: int) -> SpeakerProfile:
    return SpeakerProfile(
        name=name,
        source_path="",
        sample_rate=TARGET_SAMPLE_RATE,
        duration_s=3.0,
        voiced_fraction=0.7,
        mean_f0=150.0,
        f0_std=10.0,
        embedding=_embedding(seed),
    )


def _entry(name: str, seed: int) -> LibraryEntry:
    return LibraryEntry(profile=_profile(name, seed))


def _profile_for(spec, name: str, seed: int = 0) -> SpeakerProfile:
    samples = synthesize_utterance(
        spec, duration_s=3.0, seed=seed, sample_rate=TARGET_SAMPLE_RATE
    )
    path = f"/tmp/voice-studio-test-matrix-{name}.wav"
    write_wav(path, samples, TARGET_SAMPLE_RATE)
    return analyze_reference(path, name=name).profile


# --- similarity_matrix -------------------------------------------------------


def test_matrix_is_symmetric_with_unit_diagonal() -> None:
    table = similarity_matrix([_entry("b", 1), _entry("a", 2), _entry("c", 3)])
    assert list(table) == ["a", "b", "c"]
    for first in table:
        assert table[first][first] == 1.0
        for second in table:
            assert table[first][second] == pytest.approx(table[second][first])


def test_matrix_empty_and_single() -> None:
    assert similarity_matrix([]) == {}
    table = similarity_matrix([_entry("solo", 1)])
    assert table == {"solo": {"solo": 1.0}}


def test_matrix_matches_known_similarities() -> None:
    # Same seed twice: identical embeddings, similarity 1.0.
    table = similarity_matrix([_entry("one", 7), _entry("two", 7)])
    assert table["one"]["two"] == pytest.approx(1.0)
    # Different seeds: near-orthogonal 30-dim vectors, close to 0.
    table = similarity_matrix([_entry("one", 7), _entry("two", 8)])
    assert abs(table["one"]["two"]) < 0.3


def test_matrix_on_real_synthetic_speakers() -> None:
    profile_a = _profile_for(SPEAKER_A, "alice")
    profile_b = _profile_for(SPEAKER_B, "bob")
    profile_a2 = _profile_for(SPEAKER_A, "alice-again", seed=5)
    report = build_matrix_from_profiles([profile_a, profile_b, profile_a2])
    assert report.matrix["alice"]["alice-again"] > 0.9
    assert report.matrix["alice"]["bob"] < 0.8
    assert report.most_similar_pair is not None
    assert set(report.most_similar_pair[:2]) == {"alice", "alice-again"}


# --- nearest_neighbours ------------------------------------------------------


def test_nearest_neighbours_excludes_self_and_orders() -> None:
    table = similarity_matrix([_entry("a", 1), _entry("b", 1), _entry("c", 2)])
    neighbours = nearest_neighbours(table, "a")
    assert neighbours[0][0] == "b"  # identical embedding
    assert neighbours[0][1] == pytest.approx(1.0)
    assert all(name != "a" for name, _ in neighbours)
    assert [score for _, score in neighbours] == sorted(
        [score for _, score in neighbours], reverse=True
    )


def test_nearest_neighbours_top_n_and_errors() -> None:
    table = similarity_matrix([_entry(n, i) for i, n in enumerate("abcd")])
    assert len(nearest_neighbours(table, "a", top_n=1)) == 1
    assert len(nearest_neighbours(table, "a", top_n=99)) == 3
    with pytest.raises(KeyError):
        nearest_neighbours(table, "missing")
    with pytest.raises(ValueError):
        nearest_neighbours(table, "a", top_n=0)


# --- find_clusters -----------------------------------------------------------


def test_clusters_group_identical_voices() -> None:
    table = similarity_matrix(
        [_entry("a", 1), _entry("b", 1), _entry("c", 2), _entry("d", 2)]
    )
    clusters = find_clusters(table, 0.95)
    assert clusters == [["a", "b"], ["c", "d"]]


def test_clusters_follow_chains() -> None:
    # Hand-built table: a~b and b~c are above threshold, a~c is not —
    # union-find still puts all three in one cluster.
    table = {
        "a": {"a": 1.0, "b": 0.97, "c": 0.50},
        "b": {"a": 0.97, "b": 1.0, "c": 0.96},
        "c": {"a": 0.50, "b": 0.96, "c": 1.0},
    }
    assert find_clusters(table, 0.95) == [["a", "b", "c"]]


def test_clusters_empty_without_links_and_threshold_errors() -> None:
    table = similarity_matrix([_entry("a", 1), _entry("b", 2)])
    assert find_clusters(table, 0.95) == []
    assert find_clusters(table, 0.0) == [["a", "b"]]
    with pytest.raises(ValueError):
        find_clusters(table, 1.5)


# --- MatrixReport ------------------------------------------------------------


def test_report_stats_and_headline(tmp_path) -> None:
    library = VoiceLibrary(tmp_path / "library")
    assert build_matrix_report(library).headline() == (
        "Similarity matrix: library is empty"
    )
    library.add(_profile("alice", 1))
    library.add(_profile("bob", 2))
    report = build_matrix_report(library)
    assert report.n_voices == 2
    assert report.n_pairs == 1
    assert report.mean_similarity == pytest.approx(
        report.matrix["alice"]["bob"]
    )
    assert "2 voice(s)" in report.headline()
    assert "no duplicate clusters" in report.headline()


def test_report_json_round_trip() -> None:
    report = build_matrix_from_profiles([_profile("a", 1), _profile("b", 1)])
    data = report.to_dict()
    assert data["voices"] == ["a", "b"]
    assert data["clusters"] == [["a", "b"]]
    assert data["nearest_neighbours"]["a"][0][0] == "b"
    assert data["matrix"]["a"]["b"] == pytest.approx(1.0)
    assert "most_similar_pair" in data


def test_duplicate_profile_names_rejected() -> None:
    with pytest.raises(ValueError):
        build_matrix_from_profiles([_profile("same", 1), _profile("same", 2)])


def test_report_threshold_validated() -> None:
    with pytest.raises(ValueError):
        build_matrix_from_profiles([_profile("a", 1)], threshold=2.0)


def test_format_matrix_report_markdown(tmp_path) -> None:
    library = VoiceLibrary(tmp_path / "library")
    library.add(_profile("alice", 1))
    library.add(_profile("alice-copy", 1))
    library.add(_profile("bob", 2))
    text = format_matrix_report(build_matrix_report(library))
    assert "# Voice Similarity Matrix" in text
    assert "| alice |" in text
    assert "alice-copy" in text
    assert "## Duplicate clusters" in text
    assert "alice, alice-copy" in text
    assert "## Nearest neighbours" in text
    assert format_matrix_report(build_matrix_report(VoiceLibrary(tmp_path / "empty")))


def test_report_from_real_library(tmp_path) -> None:
    library = VoiceLibrary(tmp_path / "library")
    library.add(_profile_for(SPEAKER_A, "alice"))
    library.add(_profile_for(SPEAKER_B, "bob"))
    library.add(_profile_for(SPEAKER_A, "alice-again", seed=5))
    report = build_matrix_report(library)
    assert report.n_voices == 3
    assert report.clusters == [["alice", "alice-again"]]
    assert report.nearest("alice")[0][0] == "alice-again"
