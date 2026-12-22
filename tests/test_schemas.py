"""Unit tests for Pydantic v2 schemas and YAML config loading."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from dataef_rag.config import load_config
from dataef_rag.schemas import (
    AnswerResponse,
    ChunkingConfig,
    DocumentChunk,
    DocumentMetadata,
    RAGConfig,
    RetrievalMode,
    RetrievalQuery,
    SourceType,
)


def test_default_yaml_matches_rag_config_zero_drift() -> None:
    cfg = load_config("configs/default.yaml")
    assert isinstance(cfg, RAGConfig)
    assert cfg.embedding.provider == "mock"
    assert cfg.generation.provider == "mock"
    assert cfg.retrieval.mode == RetrievalMode.HYBRID
    assert cfg.chunking.chunk_size == 800
    assert cfg.chunking.chunk_overlap == 120


def test_extra_fields_forbidden() -> None:
    with pytest.raises(ValidationError):
        ChunkingConfig(chunk_size=500, chunk_overlap=50, unexpected_field="bad")


def test_chunk_overlap_must_be_less_than_chunk_size() -> None:
    with pytest.raises(ValidationError, match="chunk_overlap"):
        ChunkingConfig(chunk_size=200, chunk_overlap=200)
    with pytest.raises(ValidationError, match="chunk_overlap"):
        ChunkingConfig(chunk_size=200, chunk_overlap=250)


def test_whitespace_and_blank_rejection() -> None:
    with pytest.raises(ValidationError):
        RetrievalQuery(query="   \n\t  ")
    with pytest.raises(ValidationError):
        DocumentMetadata(
            source_path="   ",
            source_type=SourceType.MARKDOWN,
            checksum="abc123",
        )


def test_retrieval_query_filters_and_bounds() -> None:
    q = RetrievalQuery(
        query="  What is the budget policy?  ",
        top_k=10,
        language_filter="km",
        source_type_filter=SourceType.PDF,
        tag_filter=["finance", "sop"],
    )
    assert q.query == "What is the budget policy?"
    assert q.language_filter == "km"
    assert q.source_type_filter == SourceType.PDF

    with pytest.raises(ValidationError):
        RetrievalQuery(query="valid", top_k=0)
    with pytest.raises(ValidationError):
        RetrievalQuery(query="valid", top_k=51)


def test_document_chunk_offset_validation() -> None:
    meta = DocumentMetadata(
        source_path="docs/policy.md",
        source_type=SourceType.MARKDOWN,
        language="en",
        checksum="a" * 64,
    )
    chunk = DocumentChunk(
        chunk_id="doc1:0",
        doc_id="doc1",
        content="Sample policy content",
        chunk_index=0,
        start_char=0,
        end_char=21,
        metadata=meta,
    )
    assert chunk.end_char == 21

    with pytest.raises(ValidationError, match="end_char"):
        DocumentChunk(
            chunk_id="doc1:0",
            doc_id="doc1",
            content="Sample",
            chunk_index=0,
            start_char=10,
            end_char=10,
            metadata=meta,
        )


def test_answer_response_abstention() -> None:
    resp = AnswerResponse(
        query="Unknown question",
        answer="Insufficient evidence in the indexed knowledge base.",
        abstained=True,
    )
    assert resp.abstained is True
    assert resp.citations == []


def test_config_env_overrides(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    custom_dir = tmp_path / "custom_store"
    monkeypatch.setenv("DATAEF_PERSIST_DIR", str(custom_dir))
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11435")
    cfg = load_config("configs/default.yaml")
    assert cfg.storage.persist_dir == custom_dir
    assert cfg.embedding.ollama_base_url == "http://127.0.0.1:11435"
    assert cfg.generation.ollama_base_url == "http://127.0.0.1:11435"
