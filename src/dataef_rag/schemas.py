"""Pydantic v2 domain, configuration, API, and evaluation schemas for dataef_rag."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

LanguageCode = Literal["en", "km"]


def _require_non_empty_text(value: str, field_name: str = "value") -> str:
    """Strip surrounding whitespace and reject blank strings."""
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must not be empty or whitespace-only")
    return stripped


class StrictModel(BaseModel):
    """Base schema forbidding unknown fields across all boundaries."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=False)


class SourceType(StrEnum):
    """Supported source document formats."""

    MARKDOWN = "markdown"
    TEXT = "text"
    YAML = "yaml"
    PDF = "pdf"


class RetrievalMode(StrEnum):
    """Supported retrieval strategies."""

    DENSE = "dense"
    LEXICAL = "lexical"
    HYBRID = "hybrid"


class DocumentMetadata(StrictModel):
    """Lineage and descriptive metadata attached to every document and chunk."""

    source_path: str
    source_type: SourceType
    language: LanguageCode = "en"
    title: str | None = None
    page_number: int | None = Field(default=None, ge=1)
    tags: list[str] = Field(default_factory=list)
    checksum: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("source_path", "checksum")
    @classmethod
    def _validate_non_empty(cls, value: str, info) -> str:
        return _require_non_empty_text(value, info.field_name)


class RawDocument(StrictModel):
    """Normalized source document prior to chunking."""

    doc_id: str
    content: str
    metadata: DocumentMetadata

    @field_validator("doc_id", "content")
    @classmethod
    def _validate_non_empty(cls, value: str, info) -> str:
        return _require_non_empty_text(value, info.field_name)


class DocumentChunk(StrictModel):
    """Indexed chunk of a document with deterministic character offsets."""

    chunk_id: str
    doc_id: str
    content: str
    chunk_index: int = Field(ge=0)
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)
    section_heading: str | None = None
    metadata: DocumentMetadata

    @field_validator("chunk_id", "doc_id", "content")
    @classmethod
    def _validate_non_empty(cls, value: str, info) -> str:
        return _require_non_empty_text(value, info.field_name)

    @model_validator(mode="after")
    def _validate_offsets(self) -> DocumentChunk:
        if self.end_char <= self.start_char:
            raise ValueError("end_char must be strictly greater than start_char")
        return self


class RetrievalQuery(StrictModel):
    """Validated retrieval request with optional metadata filters."""

    query: str
    top_k: int = Field(default=5, ge=1, le=50)
    mode: RetrievalMode = RetrievalMode.HYBRID
    min_score: float = Field(default=0.0, ge=0.0)
    language_filter: LanguageCode | None = None
    source_type_filter: SourceType | None = None
    tag_filter: list[str] | None = None
    include_mcp: bool = False

    @field_validator("query")
    @classmethod
    def _validate_query(cls, value: str) -> str:
        return _require_non_empty_text(value, "query")


class RetrievedChunk(StrictModel):
    """Scored chunk returned by dense, lexical, hybrid, or MCP retrieval."""

    chunk: DocumentChunk
    score: float = Field(ge=0.0)
    rank: int = Field(ge=1)
    retriever_source: Literal["dense", "lexical", "hybrid", "mcp"]


class Citation(StrictModel):
    """Verified citation pointing to a retrieved chunk."""

    chunk_id: str
    doc_id: str
    source_path: str
    page_number: int | None = None
    section_heading: str | None = None
    quote: str

    @field_validator("chunk_id", "doc_id", "source_path", "quote")
    @classmethod
    def _validate_non_empty(cls, value: str, info) -> str:
        return _require_non_empty_text(value, info.field_name)


class AnswerResponse(StrictModel):
    """Final grounded response returned by the pipeline and API."""

    query: str
    answer: str
    abstained: bool = False
    citations: list[Citation] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    latency_ms: float = Field(default=0.0, ge=0.0)

    @field_validator("query", "answer")
    @classmethod
    def _validate_non_empty(cls, value: str, info) -> str:
        return _require_non_empty_text(value, info.field_name)


class ChunkingConfig(StrictModel):
    """Text chunking parameters."""

    chunk_size: int = Field(default=800, ge=50, le=8000)
    chunk_overlap: int = Field(default=120, ge=0)

    @model_validator(mode="after")
    def _validate_overlap(self) -> ChunkingConfig:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be strictly less than chunk_size")
        return self


class EmbeddingConfig(StrictModel):
    """Embedding provider configuration (local-first by default)."""

    provider: Literal["mock", "ollama", "gemini"] = "mock"
    model_name: str = "hash-384"
    dimensions: int = Field(default=384, ge=8, le=4096)
    batch_size: int = Field(default=32, ge=1, le=256)
    ollama_base_url: str = "http://localhost:11434"

    @field_validator("model_name", "ollama_base_url")
    @classmethod
    def _validate_non_empty(cls, value: str, info) -> str:
        return _require_non_empty_text(value, info.field_name)


class StorageConfig(StrictModel):
    """Persistent vector and lexical index storage configuration."""

    persist_dir: Path = Path(".dataef_store")
    collection_name: str = Field(default="dataef_knowledge", min_length=3, max_length=512)

    @field_validator("collection_name")
    @classmethod
    def _validate_collection_name(cls, value: str) -> str:
        return _require_non_empty_text(value, "collection_name")


class RetrievalConfig(StrictModel):
    """Hybrid retrieval and Reciprocal Rank Fusion configuration."""

    mode: RetrievalMode = RetrievalMode.HYBRID
    top_k: int = Field(default=5, ge=1, le=50)
    rrf_k: int = Field(default=60, ge=1)
    min_score: float = Field(default=0.01, ge=0.0)


class GenerationConfig(StrictModel):
    """Grounded answer generation configuration (local-first by default)."""

    provider: Literal["mock", "ollama", "gemini"] = "mock"
    model_name: str = "qwen2.5:7b-instruct"
    khmer_model_name: str | None = None
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    max_output_tokens: int = Field(default=1024, ge=64, le=8192)
    ollama_base_url: str = "http://localhost:11434"
    min_evidence_score: float = Field(default=0.01, ge=0.0)

    @field_validator("model_name", "ollama_base_url")
    @classmethod
    def _validate_non_empty(cls, value: str, info) -> str:
        return _require_non_empty_text(value, info.field_name)


class MCPConfig(StrictModel):
    """Opt-in Streamable HTTP MCP client configuration (disabled by default)."""

    enabled: bool = False
    server_url: str = "https://api.khmercosmos.com/mcp"
    token_env_var: str = "KHMER_COSMOS_MCP_TOKEN"
    timeout_seconds: float = Field(default=30.0, gt=0.0, le=120.0)
    max_retries: int = Field(default=2, ge=0, le=5)
    retry_delay_seconds: float = Field(default=2.0, ge=0.0, le=30.0)
    fetch_full_pages: bool = True

    @field_validator("server_url", "token_env_var")
    @classmethod
    def _validate_non_empty(cls, value: str, info) -> str:
        return _require_non_empty_text(value, info.field_name)


class RAGConfig(StrictModel):
    """Root configuration composing all pipeline stages."""

    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    mcp: MCPConfig = Field(default_factory=MCPConfig)


class IngestRequest(StrictModel):
    """API request payload for ingesting files or directories."""

    paths: list[str] = Field(min_length=1)

    @field_validator("paths")
    @classmethod
    def _validate_paths(cls, values: list[str]) -> list[str]:
        return [_require_non_empty_text(v, "paths[]") for v in values]


class MCPIngestRequest(StrictModel):
    """API request payload for fetching and ingesting documents from MCP."""

    query: str
    top_k: int = Field(default=5, ge=1, le=20)

    @field_validator("query")
    @classmethod
    def _validate_query(cls, value: str) -> str:
        return _require_non_empty_text(value, "query")


class IngestResponse(StrictModel):
    """API and pipeline summary of an ingestion run."""

    documents_scanned: int = Field(ge=0)
    documents_indexed: int = Field(ge=0)
    documents_skipped: int = Field(ge=0)
    chunks_indexed: int = Field(ge=0)


class HealthResponse(StrictModel):
    """API health check response."""

    status: Literal["ok"] = "ok"
    collection_count: int = Field(ge=0)
    embedding_provider: str
    generation_provider: str


class EvalCase(StrictModel):
    """Single golden benchmark question for offline evaluation."""

    question: str
    expected_sources: list[str] = Field(min_length=1)
    expected_keywords: list[str] = Field(default_factory=list)
    language: LanguageCode = "en"

    @field_validator("question")
    @classmethod
    def _validate_question(cls, value: str) -> str:
        return _require_non_empty_text(value, "question")


class EvalCaseResult(StrictModel):
    """Evaluation outcome for a single golden question."""

    question: str
    hit_at_k: bool
    reciprocal_rank: float = Field(ge=0.0, le=1.0)
    citation_valid: bool
    abstained: bool


class EvalReport(StrictModel):
    """Aggregated evaluation report across a golden dataset."""

    total_cases: int = Field(ge=0)
    top_k: int = Field(ge=1)
    hit_rate_at_k: float = Field(ge=0.0, le=1.0)
    mrr: float = Field(ge=0.0, le=1.0)
    citation_validity_rate: float = Field(ge=0.0, le=1.0)
    results: list[EvalCaseResult] = Field(default_factory=list)
