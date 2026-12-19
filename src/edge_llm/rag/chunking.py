"""Character chunking (clean-room). Default 900 chars with 120 overlap, matching the server reference."""
from __future__ import annotations

from dataclasses import dataclass

DEFAULT_SIZE = 900
DEFAULT_OVERLAP = 120


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    index: int
    start: int
    end: int
    text: str

    @property
    def chunk_id(self) -> str:
        return f"{self.doc_id}#{self.index}"


def chunk_text(
    text: str, doc_id: str = "doc", size: int = DEFAULT_SIZE, overlap: int = DEFAULT_OVERLAP
) -> list[Chunk]:
    """Split ``text`` into windows of ``size`` characters; consecutive windows share ``overlap`` characters.

    Whitespace-only windows are dropped. The last window ends exactly at the end of the text.
    """
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must satisfy 0 <= overlap < size")
    chunks: list[Chunk] = []
    step = size - overlap
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        piece = text[start:end]
        if piece.strip():
            chunks.append(Chunk(doc_id, len(chunks), start, end, piece))
        if end == len(text):
            break
        start += step
    return chunks
