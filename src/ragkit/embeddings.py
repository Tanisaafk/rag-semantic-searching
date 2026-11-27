"""Pluggable embedding backends.

Two backends implement the same :class:`Embedder` protocol:

* :class:`TfidfSvdEmbedder` — a TF-IDF vectorizer reduced with truncated SVD
  (a.k.a. Latent Semantic Analysis). Pure scikit-learn, zero downloads, fully
  deterministic. This is the default and is what the bundled evaluation runs on.
* :class:`NeuralEmbedder` — wraps ``sentence-transformers`` when it is installed.
  The import is guarded so its absence never breaks the default path.

Both return L2-normalized row vectors, so a dot product equals cosine similarity
and the vector index can stay simple.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from .config import Settings


@runtime_checkable
class Embedder(Protocol):
    """Common interface for embedding backends."""

    @property
    def dim(self) -> int:
        """Dimensionality of the produced vectors (available after :meth:`fit`)."""
        ...

    def fit(self, texts: list[str]) -> Embedder:
        """Fit any internal state (vocabulary, projection) on a corpus."""
        ...

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return an ``(len(texts), dim)`` float32 array of L2-normalized rows."""
        ...


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


class TfidfSvdEmbedder:
    """Deterministic TF-IDF + truncated-SVD (LSA) dense embedder.

    The target dimensionality is clamped to what the fitted vocabulary and
    corpus size can support, so it works even on a tiny corpus.
    """

    def __init__(self, dim: int = 128, random_state: int = 42) -> None:
        self._target_dim = dim
        self._random_state = random_state
        self._vectorizer = None
        self._svd = None
        self._dim = 0
        self._use_svd = True

    @property
    def dim(self) -> int:
        return self._dim

    def fit(self, texts: list[str]) -> TfidfSvdEmbedder:
        # Imported lazily so importing this module never hard-fails if the
        # optional science stack is being swapped out.
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        if not texts:
            raise ValueError("cannot fit an embedder on an empty corpus")

        self._vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            min_df=1,
        )
        tfidf = self._vectorizer.fit_transform(texts)

        n_features = tfidf.shape[1]
        # TruncatedSVD requires at least 2 features and n_components < n_features.
        # For a corpus too small to support that (e.g. a single tiny document),
        # fall back to the dense TF-IDF vectors so embedding never raises.
        if n_features < 2:
            self._use_svd = False
            self._dim = n_features
            return self

        # Clamp components to what the vocabulary and corpus size can support.
        max_components = max(1, min(self._target_dim, n_features - 1, len(texts) - 1))
        self._svd = TruncatedSVD(
            n_components=max_components, random_state=self._random_state
        )
        reduced = self._svd.fit_transform(tfidf)
        self._dim = reduced.shape[1]
        return self

    def embed(self, texts: list[str]) -> np.ndarray:
        if self._vectorizer is None:
            raise RuntimeError("TfidfSvdEmbedder.embed called before fit")
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        tfidf = self._vectorizer.transform(texts)
        if not self._use_svd:
            dense = np.asarray(tfidf.todense(), dtype=np.float32)
            return _l2_normalize(dense)
        reduced = self._svd.transform(tfidf)
        return _l2_normalize(np.asarray(reduced, dtype=np.float32))


class NeuralEmbedder:
    """sentence-transformers backend (optional).

    ``fit`` is a no-op because the model is pretrained; the corpus is not needed
    to embed queries.
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer  # imported lazily

        self._model = SentenceTransformer(model_name)
        self._dim = int(self._model.get_sentence_embedding_dimension())

    @property
    def dim(self) -> int:
        return self._dim

    def fit(self, texts: list[str]) -> NeuralEmbedder:
        return self

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        vectors = self._model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return _l2_normalize(np.asarray(vectors, dtype=np.float32))


def neural_available() -> bool:
    """Return ``True`` if the ``sentence-transformers`` backend can be imported."""
    try:
        import sentence_transformers  # noqa: F401
    except Exception:
        return False
    return True


def build_embedder(settings: Settings) -> Embedder:
    """Construct the configured embedder, falling back to TF-IDF when needed.

    If ``settings.embedding_backend == "neural"`` but ``sentence-transformers`` is
    not installed, this transparently returns a :class:`TfidfSvdEmbedder` so the
    offline path always works.
    """
    if settings.embedding_backend == "neural" and neural_available():
        return NeuralEmbedder(settings.neural_model)
    return TfidfSvdEmbedder(dim=settings.embedding_dim)
