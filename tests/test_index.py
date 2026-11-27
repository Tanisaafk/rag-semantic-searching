"""Tests for the NumPy cosine index: nearest-neighbour correctness on a toy set."""

from __future__ import annotations

import numpy as np
import pytest

from ragkit.config import Settings
from ragkit.index import NumpyCosineIndex, build_index


def _normalize(vec: np.ndarray) -> np.ndarray:
    return (vec / np.linalg.norm(vec)).astype(np.float32)


def test_returns_nearest_neighbour_first():
    index = NumpyCosineIndex()
    # Three axis-aligned unit vectors.
    vectors = np.eye(3, dtype=np.float32)
    index.add(vectors, ["x", "y", "z"])

    # A query pointing mostly along the x axis should return "x" first.
    query = _normalize(np.array([0.9, 0.1, 0.0], dtype=np.float32))
    results = index.search(query, k=3)
    assert results[0][0] == "x"
    assert [r[0] for r in results] == ["x", "y", "z"]


def test_scores_are_descending():
    index = NumpyCosineIndex()
    rng = np.random.default_rng(0)
    vectors = np.stack([_normalize(rng.standard_normal(8)) for _ in range(20)])
    ids = [f"v{i}" for i in range(20)]
    index.add(vectors, ids)

    results = index.search(vectors[5], k=10)
    scores = [s for _, s in results]
    assert scores == sorted(scores, reverse=True)
    # A vector is most similar to itself.
    assert results[0][0] == "v5"
    assert results[0][1] == pytest.approx(1.0, abs=1e-5)


def test_k_larger_than_corpus_is_clamped():
    index = NumpyCosineIndex()
    index.add(np.eye(2, dtype=np.float32), ["a", "b"])
    results = index.search(np.array([1.0, 0.0], dtype=np.float32), k=10)
    assert len(results) == 2


def test_empty_index_returns_no_results():
    index = NumpyCosineIndex()
    assert index.search(np.array([1.0, 0.0], dtype=np.float32), k=5) == []
    assert len(index) == 0


def test_mismatched_ids_and_vectors_raise():
    index = NumpyCosineIndex()
    with pytest.raises(ValueError):
        index.add(np.eye(2, dtype=np.float32), ["only-one-id"])


def test_incremental_add_accumulates():
    index = NumpyCosineIndex()
    index.add(np.eye(2, dtype=np.float32), ["a", "b"])
    index.add(np.array([[0.0, 1.0]], dtype=np.float32), ["c"])
    assert len(index) == 3


def test_build_index_defaults_to_numpy():
    assert isinstance(build_index(Settings(), dim=8), NumpyCosineIndex)
