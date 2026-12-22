"""Embedding providers (local-first deterministic hash, Ollama, and opt-in Gemini)."""

from __future__ import annotations

import hashlib
import math
import os
import re
from typing import Protocol, runtime_checkable

import httpx

from dataef_rag.schemas import EmbeddingConfig

_TOKEN_RE = re.compile(r"[\w\u1780-\u17FF]+")


@runtime_checkable
class Embedder(Protocol):
    """Protocol implemented by all embedding providers."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of document chunk strings."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""
        ...


class DeterministicHashEmbedder:
    """Offline, zero-dependency unit-norm hash embedder for tests and air-gapped dev."""

    def __init__(self, dimensions: int = 384) -> None:
        self.dimensions = dimensions

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dimensions
        normalized = text.lower().strip()
        tokens = _TOKEN_RE.findall(normalized)
        features = list(tokens)
        # Add character 3-grams for subword and Khmer syllable overlap
        compact = re.sub(r"\s+", " ", normalized)
        if len(compact) >= 3:
            features.extend(compact[i : i + 3] for i in range(len(compact) - 2))

        if not features:
            vec[0] = 1.0
            return vec

        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dimensions
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            vec[0] = 1.0
            return vec
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


class OllamaEmbedder:
    """Local Ollama HTTP embedding provider."""

    def __init__(
        self,
        model_name: str = "nomic-embed-text",
        base_url: str = "http://localhost:11434",
        timeout: float = 120.0,
    ) -> None:
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(
                f"{self.base_url}/api/embed",
                json={"model": self.model_name, "input": texts},
            )
            resp.raise_for_status()
            data = resp.json()
            embeddings = data.get("embeddings")
            if not isinstance(embeddings, list):
                raise TypeError("Unexpected Ollama /api/embed response format")
            return embeddings

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class GeminiEmbedder:
    """Opt-in Google Gemini embedding provider (requires GEMINI_API_KEY)."""

    def __init__(self, model_name: str = "gemini-embedding-001", batch_size: int = 32) -> None:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY environment variable is required when embedding.provider='gemini'"
            )
        try:
            from google import genai
        except ImportError as exc:
            raise RuntimeError(
                "google-genai package is not installed. Install with: uv sync --extra gemini"
            ) from exc

        self._client = genai.Client(api_key=api_key)
        self.model_name = model_name
        self.batch_size = batch_size

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            result = self._client.models.embed_content(
                model=self.model_name,
                contents=batch,
            )
            for emb in result.embeddings:
                vectors.append(list(emb.values))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def create_embedder(config: EmbeddingConfig) -> Embedder:
    """Instantiate the configured embedding provider."""
    if config.provider == "mock":
        return DeterministicHashEmbedder(dimensions=config.dimensions)
    if config.provider == "ollama":
        return OllamaEmbedder(
            model_name=config.model_name,
            base_url=config.ollama_base_url,
        )
    if config.provider == "gemini":
        return GeminiEmbedder(
            model_name=config.model_name,
            batch_size=config.batch_size,
        )
    raise ValueError(f"Unsupported embedding provider: {config.provider}")
