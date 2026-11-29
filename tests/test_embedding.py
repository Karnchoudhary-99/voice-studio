"""Unit tests for speaker embeddings: shape, normalisation, similarity."""

import numpy as np
import pytest

from voice_studio.audio import frame_signal
from voice_studio.embedding import (
    EMBEDDING_DIM,
    SpeakerEmbedding,
    average_embeddings,
    cosine_similarity,
    embed_features,
)
from voice_studio.features import mfcc, pitch_track, spectral_centroid
from voice_studio.synth import SPEAKER_A, SPEAKER_B, synthesize_utterance

SR = 16000


def _features_for(spec, seed):
    samples = synthesize_utterance(spec, duration_s=3.0, seed=seed, sample_rate=SR)
    frames = frame_signal(samples, SR)
    return mfcc(frames, SR), pitch_track(frames, SR), spectral_centroid(frames, SR)


def test_embedding_dimension_and_unit_norm():
    mfccs, f0s, centroids = _features_for(SPEAKER_A, seed=1)
    embedding = embed_features(mfccs, f0s, centroids)
    assert embedding.vector.shape == (EMBEDDING_DIM,)
    assert float(np.linalg.norm(embedding.vector)) == pytest.approx(1.0)
    assert embedding.mean_f0 == pytest.approx(SPEAKER_A.base_f0, rel=0.25)
    assert embedding.voiced_fraction > 0.5


def test_same_speaker_more_similar_than_cross_speaker():
    emb_a1 = embed_features(*_features_for(SPEAKER_A, seed=1))
    emb_a2 = embed_features(*_features_for(SPEAKER_A, seed=2))
    emb_b1 = embed_features(*_features_for(SPEAKER_B, seed=1))
    same = cosine_similarity(emb_a1, emb_a2)
    cross = cosine_similarity(emb_a1, emb_b1)
    assert same > cross
    assert same - cross > 0.05, f"same={same:.3f} cross={cross:.3f}"
    assert same > 0.9


def test_cosine_similarity_identical_is_one():
    embedding = embed_features(*_features_for(SPEAKER_A, seed=1))
    assert cosine_similarity(embedding, embedding) == pytest.approx(1.0)


def test_embed_features_rejects_empty_frames():
    with pytest.raises(ValueError, match="zero frames"):
        embed_features(
            np.empty((0, 13)),
            np.empty(0),
            np.empty(0),
        )


def test_embedding_round_trip_through_list():
    embedding = embed_features(*_features_for(SPEAKER_B, seed=3))
    restored = SpeakerEmbedding.from_list(
        embedding.to_list(), embedding.mean_f0, embedding.f0_std, embedding.voiced_fraction
    )
    np.testing.assert_allclose(restored.vector, embedding.vector)
    assert cosine_similarity(embedding, restored) == pytest.approx(1.0)


def test_embedding_rejects_wrong_dimension():
    with pytest.raises(ValueError, match="30 dims"):
        SpeakerEmbedding(vector=np.zeros(10), mean_f0=120.0, f0_std=5.0, voiced_fraction=0.8)


def test_embedding_rejects_zero_vector():
    with pytest.raises(ValueError, match="all zeros"):
        SpeakerEmbedding(
            vector=np.zeros(EMBEDDING_DIM), mean_f0=120.0, f0_std=5.0, voiced_fraction=0.8
        )


def test_average_embeddings_of_identical_is_itself():
    embedding = embed_features(*_features_for(SPEAKER_A, seed=1))
    averaged = average_embeddings([embedding, embedding])
    assert cosine_similarity(averaged, embedding) == pytest.approx(1.0)
    assert averaged.mean_f0 == pytest.approx(embedding.mean_f0)


def test_average_embeddings_weights_pull_toward_heavier():
    emb_a = embed_features(*_features_for(SPEAKER_A, seed=1))
    emb_b = embed_features(*_features_for(SPEAKER_B, seed=1))
    heavy_a = average_embeddings([emb_a, emb_b], weights=[3.0, 1.0])
    even = average_embeddings([emb_a, emb_b])
    assert cosine_similarity(heavy_a, emb_a) > cosine_similarity(even, emb_a)
    assert cosine_similarity(heavy_a, emb_a) > cosine_similarity(heavy_a, emb_b)
    assert heavy_a.mean_f0 == pytest.approx(0.75 * emb_a.mean_f0 + 0.25 * emb_b.mean_f0)


def test_average_embeddings_rejects_bad_input():
    embedding = embed_features(*_features_for(SPEAKER_A, seed=1))
    with pytest.raises(ValueError, match="zero embeddings"):
        average_embeddings([])
    with pytest.raises(ValueError, match="must match"):
        average_embeddings([embedding], weights=[1.0, 2.0])
    with pytest.raises(ValueError, match="positive value"):
        average_embeddings([embedding], weights=[0.0])
