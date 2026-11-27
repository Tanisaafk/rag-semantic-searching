"""Pluggable vector indexes.

Both implementations share the :class:`VectorIndex` protocol:

* :class:`NumpyCosineIndex` — a brute-force cosine index backed by a single
  matrix multiply. Exact, dependency-free, and fast enough for corpora up to
  ~100k vectors. This is the default.
* :class:`FaissIndex` — wraps FAISS ``IndexFlatIP`` when the library is present,
  for larger corpora. Same interface, same (exact, inner-product) semantics.

Vectors are assumed L2-normalized on the way in (the embedders guarantee this),
so inner product equals cosine similarity.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from .config import Settings


@runtime_checkable
class VectorIndex(Protocol):
    """Common interface for nearest-neighbour indexes."""

    def add(self, vectors: np.ndarray, ids: list[str]) -> None:
        """Add ``vectors`` (one row each) under the parallel ``ids``."""
        ...

    def search(self, query: np.ndarray, k: int) -> list[tuple[str, float]]:
        """Return up to ``k`` ``(id, score)`` pairs, highest score first."""
        ...

    def __len__(self) -> int:
        """Number of indexed vectors."""
        ...


class NumpyCosineIndex:
    """Exact brute-force cosine-similarity index using NumPy."""

    def __init__(self) -> None:
        self._vectors: np.ndarray | None = None
        self._ids: list[str] = []

    def add(self, vectors: np.ndarray, ids: list[str]) -> None:
        if len(ids) != vectors.shape[0]:
            raise ValueError("number of ids must match number of vectors")
        block = np.asarray(vectors, dtype=np.float32)
        if self._vectors is None:
            self._vectors = block.copy()
        else:
            if block.shape[1] != self._vectors.shape[1]:
                raise ValueError("vector dimensionality mismatch")
            self._vectors = np.vstack([self._vectors, block])
        self._ids.extend(ids)

    def search(self, query: np.ndarray, k: int) -> list[tuple[str, float]]:
        if self._vectors is None or not self._ids:
            return []
        q = np.asarray(query, dtype=np.float32).reshape(-1)
        scores = self._vectors @ q  # cosine similarity for normalized vectors
        k = min(k, len(self._ids))
        # argpartition for the top-k, then sort just those k by score.
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(self._ids[i], float(scores[i])) for i in top]

    def __len__(self) -> int:
        return len(self._ids)


class FaissIndex:
    """FAISS ``IndexFlatIP`` wrapper (optional)."""

    def __init__(self, dim: int) -> None:
        import faiss  # imported lazily

        self._faiss = faiss
        self._index = faiss.IndexFlatIP(dim)
        self._ids: list[str] = []

    def add(self, vectors: np.ndarray, ids: list[str]) -> None:
        if len(ids) != vectors.shape[0]:
            raise ValueError("number of ids must match number of vectors")
        self._index.add(np.asarray(vectors, dtype=np.float32))
        self._ids.extend(ids)

    def search(self, query: np.ndarray, k: int) -> list[tuple[str, float]]:
        if not self._ids:
            return []
        q = np.asarray(query, dtype=np.float32).reshape(1, -1)
        k = min(k, len(self._ids))
        scores, indices = self._index.search(q, k)
        return [
            (self._ids[i], float(s))
            for s, i in zip(scores[0], indices[0], strict=True)
            if i != -1
        ]

    def __len__(self) -> int:
        return len(self._ids)


def faiss_available() -> bool:
    """Return ``True`` if FAISS can be imported."""
    try:
        import faiss  # noqa: F401
    except Exception:
        return False
    return True


def build_index(settings: Settings, dim: int) -> VectorIndex:
    """Construct the configured index, falling back to NumPy when FAISS is absent."""
    if settings.index_backend == "faiss" and faiss_available():
        return FaissIndex(dim)
    return NumpyCosineIndex()
