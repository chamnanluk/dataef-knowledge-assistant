"""Unit tests for embeddings, ChromaDB+BM25 store, checksum idempotency, and RRF retrieval."""

from __future__ import annotations

from pathlib import Path

from dataef_rag.indexing.embeddings import DeterministicHashEmbedder
from dataef_rag.indexing.store import HybridIndexStore
from dataef_rag.ingestion.chunker import chunk_document
from dataef_rag.ingestion.loaders import compute_sha256
from dataef_rag.retrieval.retriever import HybridRetriever
from dataef_rag.schemas import (
    ChunkingConfig,
    DocumentMetadata,
    RawDocument,
    RetrievalConfig,
    RetrievalMode,
    RetrievalQuery,
    SourceType,
    StorageConfig,
)


def _make_doc(
    source_path: str,
    content: str,
    *,
    language: str = "en",
    tags: list[str] | None = None,
) -> RawDocument:
    checksum = compute_sha256(content)
    return RawDocument(
        doc_id=checksum[:16],
        content=content,
        metadata=DocumentMetadata(
            source_path=source_path,
            source_type=SourceType.MARKDOWN,
            language=language,  # type: ignore[arg-type]
            tags=tags or [],
            checksum=checksum,
        ),
    )


def test_store_checksum_idempotency_and_update(tmp_path: Path) -> None:
    embedder = DeterministicHashEmbedder(dimensions=128)
    store = HybridIndexStore(
        StorageConfig(persist_dir=tmp_path / "store", collection_name="test_col"),
        embedder,
    )
    chunk_cfg = ChunkingConfig(chunk_size=200, chunk_overlap=20)

    doc_v1 = _make_doc("docs/budget.md", "Annual budget review happens in October.")
    was_indexed, n1 = store.upsert_document(doc_v1, chunk_document(doc_v1, chunk_cfg))
    assert was_indexed is True
    assert n1 == 1
    assert store.count() == 1

    # Re-ingesting identical content should skip
    was_indexed_again, n2 = store.upsert_document(doc_v1, chunk_document(doc_v1, chunk_cfg))
    assert was_indexed_again is False
    assert n2 == 0
    assert store.count() == 1

    # Updating content should replace old chunks cleanly
    doc_v2 = _make_doc("docs/budget.md", "Annual budget review happens in November.")
    was_updated, n3 = store.upsert_document(doc_v2, chunk_document(doc_v2, chunk_cfg))
    assert was_updated is True
    assert n3 == 1
    assert store.count() == 1


def test_hybrid_rrf_retrieval_and_metadata_filters(tmp_path: Path) -> None:
    embedder = DeterministicHashEmbedder(dimensions=128)
    store = HybridIndexStore(
        StorageConfig(persist_dir=tmp_path / "store", collection_name="test_col"),
        embedder,
    )
    chunk_cfg = ChunkingConfig(chunk_size=300, chunk_overlap=30)

    docs = [
        _make_doc(
            "docs/security.md",
            "# Security\nAll internal APIs require mutual TLS and rotated tokens.",
            language="en",
            tags=["security"],
        ),
        _make_doc(
            "docs/leave_km.md",
            "# គោលនយោបាយឈប់សម្រាក\nបុគ្គលិកអាចសុំឈប់សម្រាកប្រចាំឆ្នាំបាន ១៨ ថ្ងៃ។",
            language="km",
            tags=["hr"],
        ),
    ]
    for doc in docs:
        store.upsert_document(doc, chunk_document(doc, chunk_cfg))

    retriever = HybridRetriever(store, RetrievalConfig(mode=RetrievalMode.HYBRID, top_k=5))

    # Hybrid query for English security doc
    hits = retriever.retrieve(RetrievalQuery(query="mutual TLS rotated tokens", top_k=3))
    assert len(hits) >= 1
    assert hits[0].chunk.metadata.source_path == "docs/security.md"
    assert hits[0].rank == 1
    assert hits[0].retriever_source == "hybrid"

    # Language filter for Khmer doc
    km_hits = retriever.retrieve(
        RetrievalQuery(query="ឈប់សម្រាក", top_k=3, language_filter="km")
    )
    assert len(km_hits) == 1
    assert km_hits[0].chunk.metadata.language == "km"

    # Tag filter excluding security
    hr_hits = retriever.retrieve(
        RetrievalQuery(query="mutual TLS", top_k=3, tag_filter=["hr"])
    )
    assert all("hr" in h.chunk.metadata.tags for h in hr_hits)
