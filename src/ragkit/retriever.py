"""Retrieval: glue between chunking, embeddings, and the vector index.

The retriever owns the chunk store and answers ``query`` with ranked passages.
It is deliberately backend-agnostic — it holds an :class:`Embedder` and a
:class:`VectorIndex` and never cares which concrete implementation it got.
"""

from __future__ import annotations

from dataclasses import dataclass

from .chunking import Chunk, chunk_text
from .config import Settings
from .embeddings import Embedder, build_embedder
from .index import VectorIndex, build_index


@dataclass(frozen=True)
class RetrievedPassage:
    """A single retrieval result.

    Attributes:
        chunk_id: Unique id of the retrieved chunk (``"{doc_id}::{index}"``).
        doc_id: Source document id.
        text: The chunk text.
        score: Cosine similarity to the query in ``[-1, 1]``.
    """

    chunk_id: str
    doc_id: str
    text: str
    score: float


@dataclass(frozen=True)
class Document:
    """An input document to ingest."""

    doc_id: str
    text: str


class Retriever:
    """Embeds a corpus into a vector index and answers similarity queries."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self._embedder: Embedder = build_embedder(self.settings)
        self._index: VectorIndex | None = None
        self._chunks: dict[str, Chunk] = {}

    @property
    def num_chunks(self) -> int:
        return len(self._chunks)

    def index(self, documents: list[Document]) -> None:
        """Chunk, embed, and index ``documents``.

        The embedder is (re)fit on the full set of chunk texts so the TF-IDF
        vocabulary reflects the whole corpus. Call once per corpus.
        """
        if not documents:
            raise ValueError("cannot index an empty document set")

        chunks: list[Chunk] = []
        for doc in documents:
            chunks.extend(
                chunk_text(
                    doc.text,
                    doc.doc_id,
                    chunk_size=self.settings.chunk_size,
                    chunk_overlap=self.settings.chunk_overlap,
                )
            )
        if not chunks:
            raise ValueError("documents produced no chunks")

        texts = [c.text for c in chunks]
        self._embedder.fit(texts)
        vectors = self._embedder.embed(texts)

        self._index = build_index(self.settings, dim=self._embedder.dim)
        chunk_ids = [f"{c.doc_id}::{c.index}" for c in chunks]
        self._index.add(vectors, chunk_ids)
        self._chunks = dict(zip(chunk_ids, chunks, strict=True))

    def query(
        self,
        question: str,
        top_k: int | None = None,
        *,
        unique_documents: bool = False,
    ) -> list[RetrievedPassage]:
        """Return the most similar passages, optionally limiting each source to one.

        When ``unique_documents`` is enabled, results are scanned in ranked order
        and only the best passage for each document is returned. The index is
        asked for all chunks so a source with many matching chunks cannot crowd
        out other documents before this filtering step.
        """
        if self._index is None:
            raise RuntimeError("Retriever.query called before index()")
        k = self.settings.top_k if top_k is None else top_k
        if k <= 0:
            raise ValueError("top_k must be positive")
        query_vec = self._embedder.embed([question])
        if query_vec.shape[0] == 0:
            return []
        hits = self._index.search(query_vec[0], len(self._chunks) if unique_documents else k)
        passages: list[RetrievedPassage] = []
        seen_documents: set[str] = set()
        for chunk_id, score in hits:
            chunk = self._chunks[chunk_id]
            if unique_documents and chunk.doc_id in seen_documents:
                continue
            passages.append(
                RetrievedPassage(
                    chunk_id=chunk_id,
                    doc_id=chunk.doc_id,
                    text=chunk.text,
                    score=score,
                )
            )
            seen_documents.add(chunk.doc_id)
            if len(passages) == k:
                break
        return passages
