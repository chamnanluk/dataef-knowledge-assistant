"""Grounded prompt templates and context formatting for citation-enforced RAG."""

from __future__ import annotations

import re

from dataef_rag.schemas import RetrievedChunk

_KHMER_RE = re.compile(r"[\u1780-\u17FF\u19E0-\u19FF]")

SYSTEM_PROMPT = """You are DataEF Knowledge Assistant, a strict evidence-grounded assistant.
Rules:
1. Answer ONLY using the provided context chunks below. Do not use outside knowledge.
2. Cite supporting evidence inline using exact chunk IDs in square brackets, e.g. [abc123:0].
3. If the context does not contain enough information to answer the question, reply starting with:
   ABSTAIN: Insufficient evidence in the indexed knowledge base.
4. Language rule: Always reply ONLY in Khmer (ភាសាខ្មែរ) when the user asks in Khmer, or ONLY in English when the user asks in English. NEVER reply in Chinese or any other unrelated language."""


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks with lineage headers for LLM grounding."""
    blocks: list[str] = []
    for item in chunks:
        c = item.chunk
        meta = c.metadata
        header_parts = [f"chunk_id={c.chunk_id}", f"source={meta.source_path}"]
        if c.section_heading:
            header_parts.append(f"section={c.section_heading}")
        if meta.page_number is not None:
            header_parts.append(f"page={meta.page_number}")
        header = " | ".join(header_parts)
        blocks.append(f"[{header}]\n{c.content}")
    return "\n\n---\n\n".join(blocks)


def build_user_prompt(query: str, chunks: list[RetrievedChunk]) -> str:
    """Build the grounded user prompt containing formatted evidence and the question."""
    context = format_context(chunks)
    is_khmer = len(_KHMER_RE.findall(query)) >= 3
    lang_instruction = (
        "Output language: Khmer (ភាសាខ្មែរ) ONLY. Do NOT use Chinese."
        if is_khmer
        else "Output language: English ONLY. Do NOT use Chinese."
    )
    return (
        f"Context:\n{context}\n\n"
        f"Question: {query}\n"
        f"{lang_instruction}\n\n"
        "Answer (cite chunk IDs in [chunk_id] format, or start with ABSTAIN: if unsupported):"
    )
