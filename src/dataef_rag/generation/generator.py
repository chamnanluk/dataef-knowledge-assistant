"""Grounded answer generators (Mock, local Ollama, and opt-in Gemini) + citation filtering."""

from __future__ import annotations

import os
import re
from typing import Protocol, runtime_checkable

import httpx

from dataef_rag.generation.prompts import SYSTEM_PROMPT, build_user_prompt
from dataef_rag.schemas import Citation, GenerationConfig, RetrievedChunk

_CITATION_TAG_RE = re.compile(r"\[([A-Za-z0-9_:-]+:\d+)\]")
_KHMER_RE = re.compile(r"[\u1780-\u17FF\u19E0-\u19FF]")
_WORD_RE = re.compile(r"[\w\u1780-\u17FF]{2,}")
_STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "that",
    "this",
    "what",
    "when",
    "where",
    "which",
    "who",
    "how",
    "are",
    "was",
    "were",
    "can",
    "does",
    "from",
    "into",
    "about",
}


@runtime_checkable
class Generator(Protocol):
    """Protocol implemented by all grounded answer generators."""

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> tuple[str, list[str], bool]:
        """Generate (answer_text, cited_chunk_ids, abstained) from query and retrieved chunks."""
        ...


def extract_citation_ids(text: str) -> list[str]:
    """Extract unique [chunk_id] references in order of appearance."""
    seen: set[str] = set()
    ordered: list[str] = []
    for match in _CITATION_TAG_RE.finditer(text):
        cid = match.group(1)
        if cid not in seen:
            seen.add(cid)
            ordered.append(cid)
    return ordered


def filter_valid_citations(
    cited_ids: list[str],
    chunks: list[RetrievedChunk],
    answer_text: str = "",
) -> list[Citation]:
    """Keep only citations whose chunk_id exists in retrieved chunks (anti-hallucination)."""
    chunk_map = {item.chunk.chunk_id: item.chunk for item in chunks}
    candidate_ids = list(dict.fromkeys([*cited_ids, *extract_citation_ids(answer_text)]))

    valid: list[Citation] = []
    for cid in candidate_ids:
        chunk = chunk_map.get(cid)
        if chunk is None:
            continue
        snippet = chunk.content[:200].strip()
        valid.append(
            Citation(
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                source_path=chunk.metadata.source_path,
                page_number=chunk.metadata.page_number,
                section_heading=chunk.section_heading,
                quote=snippet,
            )
        )
    return valid


class MockGenerator:
    """Deterministic offline generator for tests and local air-gapped execution."""

    def __init__(self, min_evidence_score: float = 0.01) -> None:
        self.min_evidence_score = min_evidence_score

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> tuple[str, list[str], bool]:
        if not chunks or chunks[0].score < self.min_evidence_score:
            return (
                "Insufficient evidence in the indexed knowledge base to answer this question.",
                [],
                True,
            )

        query_terms = {
            tok for tok in _WORD_RE.findall(query.lower()) if tok not in _STOPWORDS
        }
        if query_terms:
            combined_text = " ".join(item.chunk.content.lower() for item in chunks[:3])
            has_overlap = any(term in combined_text for term in query_terms)
            if not has_overlap:
                return (
                    "Insufficient evidence in the indexed knowledge base to answer this question.",
                    [],
                    True,
                )

        top_chunks = chunks[:2]
        excerpts = []
        cited_ids: list[str] = []
        for item in top_chunks:
            cid = item.chunk.chunk_id
            cited_ids.append(cid)
            summary = " ".join(item.chunk.content.split())[:220]
            excerpts.append(f"{summary} [{cid}]")

        answer = "Based on the indexed knowledge base: " + " | ".join(excerpts)
        return answer, cited_ids, False


class OllamaGenerator:
    """Local Ollama chat generator."""

    def __init__(
        self,
        model_name: str = "qwen2.5:7b-instruct",
        khmer_model_name: str | None = None,
        base_url: str = "http://localhost:11434",
        temperature: float = 0.1,
        max_output_tokens: int = 1024,
        timeout: float = 300.0,
    ) -> None:
        self.model_name = model_name
        self.khmer_model_name = khmer_model_name
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.timeout = timeout

    def select_model(self, query: str) -> str:
        """Route Khmer queries to khmer_model_name when configured."""
        if self.khmer_model_name and len(_KHMER_RE.findall(query)) >= 3:
            return self.khmer_model_name
        return self.model_name

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> tuple[str, list[str], bool]:
        if not chunks:
            return (
                "Insufficient evidence in the indexed knowledge base to answer this question.",
                [],
                True,
            )
        user_prompt = build_user_prompt(query, chunks)
        active_model = self.select_model(query)
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": active_model,
                    "stream": False,
                    "options": {
                        "temperature": self.temperature,
                        "num_predict": self.max_output_tokens,
                    },
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                },
            )
            resp.raise_for_status()
            data = resp.json()
            text = str(data.get("message", {}).get("content", "")).strip()

        abstained = text.upper().startswith("ABSTAIN:") or not text
        if not text:
            text = "Insufficient evidence in the indexed knowledge base to answer this question."
        cited_ids = extract_citation_ids(text)
        return text, cited_ids, abstained


class GeminiGenerator:
    """Opt-in Google Gemini generator (requires GEMINI_API_KEY)."""

    def __init__(
        self,
        model_name: str = "gemini-2.5-flash",
        temperature: float = 0.1,
        max_output_tokens: int = 1024,
    ) -> None:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY environment variable is required when generation.provider='gemini'"
            )
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise RuntimeError(
                "google-genai package is not installed. Install with: uv sync --extra gemini"
            ) from exc

        self._client = genai.Client(api_key=api_key)
        self._types = types
        self.model_name = model_name
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> tuple[str, list[str], bool]:
        if not chunks:
            return (
                "Insufficient evidence in the indexed knowledge base to answer this question.",
                [],
                True,
            )
        user_prompt = build_user_prompt(query, chunks)
        response = self._client.models.generate_content(
            model=self.model_name,
            contents=user_prompt,
            config=self._types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=self.temperature,
                max_output_tokens=self.max_output_tokens,
            ),
        )
        text = (response.text or "").strip()
        abstained = text.upper().startswith("ABSTAIN:") or not text
        if not text:
            text = "Insufficient evidence in the indexed knowledge base to answer this question."
        cited_ids = extract_citation_ids(text)
        return text, cited_ids, abstained


def create_generator(config: GenerationConfig) -> Generator:
    """Instantiate the configured grounded answer generator."""
    if config.provider == "mock":
        return MockGenerator(min_evidence_score=config.min_evidence_score)
    if config.provider == "ollama":
        return OllamaGenerator(
            model_name=config.model_name,
            khmer_model_name=config.khmer_model_name,
            base_url=config.ollama_base_url,
            temperature=config.temperature,
            max_output_tokens=config.max_output_tokens,
        )
    if config.provider == "gemini":
        return GeminiGenerator(
            model_name=config.model_name,
            temperature=config.temperature,
            max_output_tokens=config.max_output_tokens,
        )
    raise ValueError(f"Unsupported generation provider: {config.provider}")
