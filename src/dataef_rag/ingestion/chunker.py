"""Heading-aware recursive text chunker with Khmer-safe boundaries."""

from __future__ import annotations

import re
import unicodedata

from dataef_rag.schemas import ChunkingConfig, DocumentChunk, RawDocument, SourceType

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)
_KHMER_COENG = "\u17D2"


def _safe_split_index(text: str, target_idx: int, min_idx: int = 1) -> int:
    """Adjust split index backward so Unicode combining marks and Khmer coeng clusters stay intact."""
    idx = min(target_idx, len(text))
    while idx > min_idx:
        ch = text[idx] if idx < len(text) else ""
        prev = text[idx - 1]
        if ch and unicodedata.category(ch).startswith("M"):
            idx -= 1
            continue
        if prev == _KHMER_COENG:
            idx -= 1
            continue
        break
    return max(idx, min_idx)


def _split_markdown_sections(content: str) -> list[tuple[str | None, str, int]]:
    """Split markdown into (heading, section_text, start_offset) tuples."""
    matches = list(_HEADING_RE.finditer(content))
    if not matches:
        return [(None, content, 0)]

    sections: list[tuple[str | None, str, int]] = []
    if matches[0].start() > 0:
        preamble = content[: matches[0].start()].strip()
        if preamble:
            offset = content.index(preamble)
            sections.append((None, preamble, offset))

    for i, match in enumerate(matches):
        heading = match.group(2).strip()
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(content)
        section_text = content[start:end].strip()
        if section_text:
            sections.append((heading, section_text, start))
    return sections


def _find_split_point(text: str, max_len: int) -> int:
    """Find a clean natural boundary <= max_len, falling back to safe codepoint split."""
    if len(text) <= max_len:
        return len(text)

    window = text[:max_len]
    for sep in ("\n\n", "\n", "។ ", ". ", "? ", "! ", " "):
        pos = window.rfind(sep)
        if pos >= max_len // 3:
            return pos + len(sep.rstrip())

    return _safe_split_index(text, max_len)


def _recursive_slice(
    text: str,
    base_offset: int,
    chunk_size: int,
    chunk_overlap: int,
) -> list[tuple[str, int, int]]:
    """Slice text into overlapping (chunk_text, start_char, end_char) windows."""
    results: list[tuple[str, int, int]] = []
    pos = 0
    length = len(text)

    while pos < length:
        remaining = length - pos
        if remaining <= chunk_size:
            piece = text[pos:].strip()
            if piece:
                rel_start = text.find(piece, pos)
                start_char = base_offset + rel_start
                end_char = start_char + len(piece)
                results.append((piece, start_char, end_char))
            break

        split_len = _find_split_point(text[pos:], chunk_size)
        raw_slice = text[pos : pos + split_len]
        piece = raw_slice.strip()
        if piece:
            rel_start = text.find(piece, pos, pos + split_len)
            start_char = base_offset + rel_start
            end_char = start_char + len(piece)
            results.append((piece, start_char, end_char))

        step = max(1, split_len - chunk_overlap)
        next_pos = _safe_split_index(text, pos + step, min_idx=pos + 1)
        pos = next_pos

    return results


def chunk_document(doc: RawDocument, config: ChunkingConfig) -> list[DocumentChunk]:
    """Split a RawDocument into deterministic, metadata-preserving DocumentChunks."""
    sections = (
        _split_markdown_sections(doc.content)
        if doc.metadata.source_type == SourceType.MARKDOWN
        else [(None, doc.content, 0)]
    )

    chunks: list[DocumentChunk] = []
    chunk_idx = 0
    for heading, section_text, section_offset in sections:
        windows = _recursive_slice(
            section_text,
            base_offset=section_offset,
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
        )
        for piece, start_char, end_char in windows:
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc.doc_id}:{chunk_idx}",
                    doc_id=doc.doc_id,
                    content=piece,
                    chunk_index=chunk_idx,
                    start_char=start_char,
                    end_char=end_char,
                    section_heading=heading,
                    metadata=doc.metadata,
                )
            )
            chunk_idx += 1

    return chunks
