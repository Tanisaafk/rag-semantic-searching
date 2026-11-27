"""Document chunking.

A character-budgeted, word-aware splitter with fixed overlap. Chunking matters
for retrieval quality: chunks that are too large dilute the embedding signal,
while chunks that are too small lose context. Overlap keeps facts that straddle
a boundary retrievable from at least one chunk.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    """A contiguous slice of a source document.

    Attributes:
        text: The chunk text.
        doc_id: Identifier of the source document.
        start: Character offset of the chunk within the source document.
        index: Zero-based position of this chunk within the document.
    """

    text: str
    doc_id: str
    start: int
    index: int


def chunk_text(
    text: str,
    doc_id: str,
    *,
    chunk_size: int = 400,
    chunk_overlap: int = 80,
) -> list[Chunk]:
    """Split ``text`` into overlapping, word-aware chunks.

    The splitter advances a window of at most ``chunk_size`` characters, snapping
    the window end back to the last whitespace boundary so words are never cut in
    half (unless a single "word" is longer than ``chunk_size``). Consecutive
    chunks overlap by approximately ``chunk_overlap`` characters.

    Args:
        text: Source text to split.
        doc_id: Identifier stored on every produced chunk.
        chunk_size: Maximum chunk length in characters.
        chunk_overlap: Characters of overlap between consecutive chunks.

    Returns:
        A list of :class:`Chunk` in document order. Empty or whitespace-only
        input yields an empty list.

    Raises:
        ValueError: If ``chunk_overlap`` is not smaller than ``chunk_size``.
    """
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    normalized = text.strip()
    if not normalized:
        return []

    if len(normalized) <= chunk_size:
        return [Chunk(text=normalized, doc_id=doc_id, start=0, index=0)]

    chunks: list[Chunk] = []
    step = chunk_size - chunk_overlap
    start = 0
    index = 0
    length = len(normalized)

    while start < length:
        end = min(start + chunk_size, length)
        # Snap the window end back to a whitespace boundary when we are not at the
        # very end of the document, so we do not split a word.
        if end < length:
            boundary = normalized.rfind(" ", start, end)
            if boundary > start:
                end = boundary

        piece = normalized[start:end].strip()
        if piece:
            chunks.append(Chunk(text=piece, doc_id=doc_id, start=start, index=index))
            index += 1

        if end >= length:
            break
        # Advance the window; recompute from the actual end so overlap is measured
        # against where this chunk really finished.
        start = max(end - chunk_overlap, start + step)

    return chunks
