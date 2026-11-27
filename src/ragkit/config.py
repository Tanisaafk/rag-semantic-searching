"""Configuration for the RAG pipeline.

Settings are a plain dataclass so they are trivial to construct in code, tests,
and the API layer without pulling in a settings framework. Every field has a
sensible default that keeps the system fully offline and dependency-light.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

EmbeddingBackend = Literal["tfidf", "neural"]
IndexBackend = Literal["numpy", "faiss"]
GenerationBackend = Literal["extractive", "openai", "anthropic"]


@dataclass(frozen=True)
class Settings:
    """Immutable configuration for a :class:`~ragkit.pipeline.RAGPipeline`.

    Attributes:
        embedding_backend: Which embedding implementation to use. ``"tfidf"``
            always works offline; ``"neural"`` requires ``sentence-transformers``
            and silently falls back to ``"tfidf"`` if that package is missing.
        embedding_dim: Target dimensionality for the TF-IDF + SVD embedder. It is
            clamped down automatically when the corpus is too small to support it.
        neural_model: Model name passed to sentence-transformers when the neural
            backend is active.
        index_backend: Vector index implementation. ``"numpy"`` is always
            available; ``"faiss"`` is used only if ``faiss`` is importable.
        generation_backend: Which LLM client answers queries. ``"extractive"``
            needs no API key and returns the best passage verbatim.
        chunk_size: Target chunk length in characters.
        chunk_overlap: Overlap between consecutive chunks in characters.
        top_k: Number of passages to retrieve per query.
    """

    embedding_backend: EmbeddingBackend = "tfidf"
    embedding_dim: int = 128
    neural_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    index_backend: IndexBackend = "numpy"
    generation_backend: GenerationBackend = "extractive"
    chunk_size: int = 400
    chunk_overlap: int = 80
    top_k: int = 5
    # Fields reserved for provider adapters; read from the environment at call
    # time rather than stored here so keys never live in a serialized config.
    _reserved: tuple = field(default=(), repr=False)

    def __post_init__(self) -> None:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if self.top_k <= 0:
            raise ValueError("top_k must be positive")
