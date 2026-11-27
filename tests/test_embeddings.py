"""Tests for the TF-IDF + SVD embedder: shape, normalization, determinism."""

from __future__ import annotations

import numpy as np
import pytest

from ragkit.config import Settings
from ragkit.embeddings import TfidfSvdEmbedder, build_embedder

CORPUS = [
    "the cat sat on the mat",
    "dogs are loyal companions and good pets",
    "espresso needs a fine grind and high pressure",
    "cold brew steeps for many hours in cold water",
    "the quick brown fox jumps over the lazy dog",
    "machine learning models are trained on data",
]


def test_embed_shape_matches_dim():
    emb = TfidfSvdEmbedder(dim=4).fit(CORPUS)
    vectors = emb.embed(CORPUS)
    assert vectors.shape == (len(CORPUS), emb.dim)
    assert emb.dim <= 4


def test_embeddings_are_l2_normalized():
    emb = TfidfSvdEmbedder(dim=4).fit(CORPUS)
    vectors = emb.embed(CORPUS)
    norms = np.linalg.norm(vectors, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_embeddings_are_float32():
    emb = TfidfSvdEmbedder(dim=4).fit(CORPUS)
    assert emb.embed(CORPUS).dtype == np.float32


def test_embeddings_are_deterministic():
    v1 = TfidfSvdEmbedder(dim=4).fit(CORPUS).embed(CORPUS)
    v2 = TfidfSvdEmbedder(dim=4).fit(CORPUS).embed(CORPUS)
    assert np.allclose(v1, v2)


def test_dim_clamped_on_small_corpus():
    tiny = ["only one document here"]
    emb = TfidfSvdEmbedder(dim=128).fit(tiny)
    # Cannot exceed n_samples - 1 style limits, but must stay >= 1.
    assert emb.dim >= 1
    assert emb.embed(tiny).shape == (1, emb.dim)


def test_embed_before_fit_raises():
    with pytest.raises(RuntimeError):
        TfidfSvdEmbedder().embed(["x"])


def test_empty_input_returns_empty_matrix():
    emb = TfidfSvdEmbedder(dim=4).fit(CORPUS)
    assert emb.embed([]).shape == (0, emb.dim)


def test_similar_texts_score_higher_than_unrelated():
    emb = TfidfSvdEmbedder(dim=5).fit(CORPUS)
    query = emb.embed(["fine grind espresso pressure"])[0]
    related = emb.embed(["espresso needs a fine grind and high pressure"])[0]
    unrelated = emb.embed(["dogs are loyal companions and good pets"])[0]
    assert float(query @ related) > float(query @ unrelated)


def test_build_embedder_defaults_to_tfidf():
    emb = build_embedder(Settings())
    assert isinstance(emb, TfidfSvdEmbedder)
