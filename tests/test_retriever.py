"""Tests for the retriever and end-to-end pipeline: known query -> known doc."""

from __future__ import annotations

import pytest

from ragkit.config import Settings
from ragkit.corpus import CORPUS
from ragkit.pipeline import RAGPipeline
from ragkit.retriever import Document, Retriever


def test_known_query_returns_known_doc():
    retriever = Retriever(Settings())
    retriever.index(CORPUS)
    passages = retriever.query("How long should I steep cold brew?", top_k=3)
    doc_ids = [p.doc_id for p in passages]
    assert "cold-brew-method" in doc_ids
    # The best hit should be the relevant document.
    assert passages[0].doc_id == "cold-brew-method"


def test_query_before_index_raises():
    with pytest.raises(RuntimeError):
        Retriever(Settings()).query("anything")


def test_index_empty_documents_raises():
    with pytest.raises(ValueError):
        Retriever(Settings()).index([])


def test_scores_are_sorted_descending():
    retriever = Retriever(Settings())
    retriever.index(CORPUS)
    passages = retriever.query("espresso pressure and grind", top_k=5)
    scores = [p.score for p in passages]
    assert scores == sorted(scores, reverse=True)


def test_top_k_limits_results():
    retriever = Retriever(Settings())
    retriever.index(CORPUS)
    assert len(retriever.query("coffee", top_k=2)) == 2


def test_pipeline_extractive_answer_is_a_retrieved_passage():
    pipeline = RAGPipeline(Settings())
    pipeline.ingest(list(CORPUS))
    result = pipeline.query("How hot should brewing water be?", top_k=3)
    assert result.passages
    # The extractive client returns the top passage verbatim.
    assert result.answer == result.passages[0].text
    assert result.passages[0].doc_id == "water-temperature"


def test_pipeline_query_before_ingest_raises():
    with pytest.raises(RuntimeError):
        RAGPipeline(Settings()).query("anything")


def test_custom_documents_round_trip():
    pipeline = RAGPipeline(Settings())
    docs = [
        Document("a", "The mitochondria is the powerhouse of the cell."),
        Document("b", "Photosynthesis converts sunlight into chemical energy."),
        Document("c", "Newton's second law relates force mass and acceleration."),
    ]
    pipeline.ingest(docs)
    result = pipeline.query("what produces energy from sunlight in plants", top_k=1)
    assert result.passages[0].doc_id == "b"
