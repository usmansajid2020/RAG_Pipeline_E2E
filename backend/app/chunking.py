from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class ParsedSegment:
    """A provenance-preserving unit returned by a document parser."""

    text: str
    section: str | None = None
    page_number: int | None = None


@dataclass(frozen=True)
class TextChunk:
    text: str
    section: str | None = None
    page_number: int | None = None
    char_start: int = 0
    char_end: int = 0


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


def _normalize(text: str) -> str:
    # Preserve paragraph breaks (structure) while removing noisy spacing.
    paragraphs = [" ".join(part.split()) for part in re.split(r"\n\s*\n", text)]
    return "\n\n".join(part for part in paragraphs if part)


def _preferred_boundary(text: str, start: int, hard_end: int) -> int:
    """Choose a paragraph/sentence/word boundary near the hard limit."""
    window_start = start + max(1, int((hard_end - start) * 0.55))
    for separator in ("\n\n", ". ", "! ", "? ", "; ", ", ", " "):
        boundary = text.rfind(separator, window_start, hard_end)
        if boundary > start:
            return boundary + (1 if separator in {". ", "! ", "? "} else 0)
    return hard_end


def split_segment(segment: ParsedSegment, chunk_size: int, chunk_overlap: int) -> list[TextChunk]:
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    text = _normalize(segment.text)
    if not text:
        return []

    chunks: list[TextChunk] = []
    start = 0
    while start < len(text):
        hard_end = min(start + chunk_size, len(text))
        end = hard_end if hard_end == len(text) else _preferred_boundary(text, start, hard_end)
        piece = text[start:end].strip()
        if piece:
            leading = len(text[start:end]) - len(text[start:end].lstrip())
            chunks.append(
                TextChunk(
                    text=piece,
                    section=segment.section,
                    page_number=segment.page_number,
                    char_start=start + leading,
                    char_end=start + leading + len(piece),
                )
            )
        if end >= len(text):
            break
        # Move back for overlap, then forward to a word boundary. The max()
        # guarantees progress even for one very long token.
        next_start = max(start + 1, end - chunk_overlap)
        boundary = max(
            text.rfind(" ", start, next_start + 1),
            text.rfind("\n\n", start, next_start + 1),
        )
        start = boundary + 1 if boundary >= start else next_start
    return chunks


def split_segments(
    segments: list[ParsedSegment], chunk_size: int, chunk_overlap: int
) -> list[TextChunk]:
    chunks: list[TextChunk] = []
    for segment in segments:
        chunks.extend(split_segment(segment, chunk_size, chunk_overlap))
    return chunks


def split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Backward-compatible plain-text chunking helper."""
    return [chunk.text for chunk in split_segment(ParsedSegment(text), chunk_size, chunk_overlap)]
