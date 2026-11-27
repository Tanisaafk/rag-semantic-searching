"""Tanisa Semantic Search: offline-first retrieval and question answering."""

from __future__ import annotations

from .config import Settings
from .generate import (
    AnthropicClient,
    ExtractiveClient,
    LLMClient,
    OpenAIClient,
)
from .pipeline import RAGAnswer, RAGPipeline
from .retriever import Document, RetrievedPassage, Retriever

__version__ = "0.1.0"

__all__ = [
    "Settings",
    "RAGPipeline",
    "RAGAnswer",
    "Retriever",
    "Document",
    "RetrievedPassage",
    "LLMClient",
    "ExtractiveClient",
    "OpenAIClient",
    "AnthropicClient",
    "__version__",
]
