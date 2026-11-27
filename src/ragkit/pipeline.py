"""End-to-end RAG pipeline: ingest documents, then answer questions.

Wires together the :class:`~ragkit.retriever.Retriever` (chunking + embeddings +
index) and an :class:`~ragkit.generate.LLMClient` behind one small surface.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import Settings
from .generate import LLMClient, build_client
from .retriever import Document, RetrievedPassage, Retriever


@dataclass(frozen=True)
class RAGAnswer:
    """The result of a query.

    Attributes:
        question: The original question.
        answer: The generated (or extracted) answer.
        passages: The passages used to ground the answer, best first.
    """

    question: str
    answer: str
    passages: list[RetrievedPassage]


class RAGPipeline:
    """Ingest documents once, then answer many questions against them."""

    def __init__(
        self,
        settings: Settings | None = None,
        llm_client: LLMClient | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self.retriever = Retriever(self.settings)
        self.llm_client = llm_client or build_client(self.settings.generation_backend)
        self._ingested = False

    @property
    def ingested(self) -> bool:
        return self._ingested

    def ingest(self, documents: list[Document]) -> int:
        """Index ``documents`` and return the number of chunks created."""
        self.retriever.index(documents)
        self._ingested = True
        return self.retriever.num_chunks

    def query(
        self,
        question: str,
        top_k: int | None = None,
        *,
        unique_documents: bool = False,
    ) -> RAGAnswer:
        """Retrieve passages and generate an answer from the selected context.

        Set ``unique_documents`` to include at most one passage from each source
        in the context sent to the answer generator.
        """
        if not self._ingested:
            raise RuntimeError("RAGPipeline.query called before ingest()")
        passages = self.retriever.query(
            question, top_k=top_k, unique_documents=unique_documents
        )
        answer = self.llm_client.generate(question, passages)
        return RAGAnswer(question=question, answer=answer, passages=passages)
