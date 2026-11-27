"""Tests for the chunking module, focused on overlap correctness."""

from __future__ import annotations

import pytest

from ragkit.chunking import chunk_text


def test_short_text_is_single_chunk():
    chunks = chunk_text("hello world", "doc1", chunk_size=400, chunk_overlap=80)
    assert len(chunks) == 1
    assert chunks[0].text == "hello world"
    assert chunks[0].doc_id == "doc1"
    assert chunks[0].index == 0


def test_empty_text_yields_no_chunks():
    assert chunk_text("   ", "doc1") == []
    assert chunk_text("", "doc1") == []


def test_long_text_is_split_into_multiple_chunks():
    text = " ".join(f"word{i}" for i in range(400))
    chunks = chunk_text(text, "doc1", chunk_size=200, chunk_overlap=50)
    assert len(chunks) > 1
    assert all(c.doc_id == "doc1" for c in chunks)
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_chunks_respect_size_budget():
    text = " ".join(f"word{i}" for i in range(400))
    chunks = chunk_text(text, "doc1", chunk_size=200, chunk_overlap=50)
    # Word-aware snapping keeps each chunk within the size budget.
    assert all(len(c.text) <= 200 for c in chunks)


def test_consecutive_chunks_overlap():
    # Build text where every token is unique so overlap can be detected by
    # shared tokens between adjacent chunks.
    text = " ".join(f"token{i:03d}" for i in range(300))
    chunks = chunk_text(text, "doc1", chunk_size=180, chunk_overlap=60)
    assert len(chunks) >= 2
    for prev, curr in zip(chunks, chunks[1:], strict=False):
        prev_tokens = set(prev.text.split())
        curr_tokens = set(curr.text.split())
        # Adjacent chunks must share at least one token due to overlap.
        assert prev_tokens & curr_tokens, "adjacent chunks should overlap"


def test_no_word_is_split_across_chunks():
    text = " ".join(f"unique{i:04d}" for i in range(200))
    chunks = chunk_text(text, "doc1", chunk_size=150, chunk_overlap=40)
    all_source_tokens = set(text.split())
    for chunk in chunks:
        for tok in chunk.text.split():
            assert tok in all_source_tokens, f"token {tok!r} was split"


def test_invalid_overlap_raises():
    with pytest.raises(ValueError):
        chunk_text("some text", "doc1", chunk_size=100, chunk_overlap=100)


def test_covers_entire_document():
    text = " ".join(f"w{i}" for i in range(500))
    chunks = chunk_text(text, "doc1", chunk_size=200, chunk_overlap=50)
    # The last chunk must reach the end of the document.
    assert chunks[-1].text.endswith("w499")
