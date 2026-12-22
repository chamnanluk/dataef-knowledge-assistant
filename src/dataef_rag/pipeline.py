"""End-to-end KnowledgeAssistantPipeline orchestrator."""

from __future__ import annotations

import time
from pathlib import Path

from dataef_rag.generation.generator import (
    Generator,
    create_generator,
    filter_valid_citations,
)
from dataef_rag.indexing.embeddings import Embedder, create_embedder
from dataef_rag.indexing.store import HybridIndexStore
from dataef_rag.ingestion.chunker import chunk_document
from dataef_rag.ingestion.loaders import load_documents_from_paths
from dataef_rag.retrieval.mcp_client import StreamableHTTPMCPClient
from dataef_rag.retrieval.retriever import HybridRetriever
from dataef_rag.schemas import (
    AnswerResponse,
    IngestResponse,
    RAGConfig,
    RetrievalQuery,
)


class KnowledgeAssistantPipeline:
    """Orchestrates ingestion, hybrid indexing, retrieval, and grounded generation."""

    def __init__(
        self,
        config: RAGConfig,
        *,
        embedder: Embedder | None = None,
        generator: Generator | None = None,
        mcp_client: StreamableHTTPMCPClient | None = None,
    ) -> None:
        self.config = config
        self.embedder = embedder or create_embedder(config.embedding)
        self.store = HybridIndexStore(config.storage, self.embedder)
        self.retriever = HybridRetriever(self.store, config.retrieval)
        self.generator = generator or create_generator(config.generation)
        self.mcp_client = mcp_client or StreamableHTTPMCPClient(config.mcp)

    def ingest(self, paths: list[str | Path]) -> IngestResponse:
        """Load, normalize, chunk, and idempotently index documents from paths."""
        docs = load_documents_from_paths(paths)
        indexed = 0
        skipped = 0
        chunks_written = 0

        for doc in docs:
            if self.store.is_document_unchanged(doc):
                skipped += 1
                continue
            chunks = chunk_document(doc, self.config.chunking)
            was_indexed, num_chunks = self.store.upsert_document(doc, chunks)
            if was_indexed:
                indexed += 1
                chunks_written += num_chunks
            else:
                skipped += 1

        return IngestResponse(
            documents_scanned=len(docs),
            documents_indexed=indexed,
            documents_skipped=skipped,
            chunks_indexed=chunks_written,
        )

    def ingest_mcp(self, query: str, top_k: int = 5) -> IngestResponse:
        """Fetch documents from the configured MCP server and index them locally."""
        if not self.mcp_client.is_configured():
            raise RuntimeError(
                f"MCP token not configured in environment variable '{self.config.mcp.token_env_var}'."
            )
        docs = self.mcp_client.fetch_documents(query, top_k=top_k)
        indexed = 0
        skipped = 0
        chunks_written = 0

        for doc in docs:
            if self.store.is_document_unchanged(doc):
                skipped += 1
                continue
            chunks = chunk_document(doc, self.config.chunking)
            was_indexed, num_chunks = self.store.upsert_document(doc, chunks)
            if was_indexed:
                indexed += 1
                chunks_written += num_chunks
            else:
                skipped += 1

        return IngestResponse(
            documents_scanned=len(docs),
            documents_indexed=indexed,
            documents_skipped=skipped,
            chunks_indexed=chunks_written,
        )

    def ask(self, request: str | RetrievalQuery) -> AnswerResponse:
        """Retrieve relevant chunks and generate a grounded, cited answer."""
        start = time.perf_counter()
        query = (
            request
            if isinstance(request, RetrievalQuery)
            else RetrievalQuery(
                query=request,
                top_k=self.config.retrieval.top_k,
                mode=self.config.retrieval.mode,
                min_score=self.config.retrieval.min_score,
            )
        )

        retrieved = self.retriever.retrieve(query)
        if (self.config.mcp.enabled or query.include_mcp) and self.mcp_client.is_configured():
            mcp_hits = self.mcp_client.search(query.query, top_k=query.top_k)
            if mcp_hits:
                combined = [*retrieved, *mcp_hits]
                retrieved = [
                    item.model_copy(update={"rank": idx})
                    for idx, item in enumerate(combined, start=1)
                ]

        if not retrieved or max(r.score for r in retrieved) < self.config.generation.min_evidence_score:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return AnswerResponse(
                query=query.query,
                answer="Insufficient evidence in the indexed knowledge base to answer this question.",
                abstained=True,
                citations=[],
                retrieved_chunks=retrieved,
                latency_ms=round(elapsed_ms, 2),
            )

        answer_text, cited_ids, abstained = self.generator.generate(query.query, retrieved)
        citations = [] if abstained else filter_valid_citations(cited_ids, retrieved, answer_text)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        return AnswerResponse(
            query=query.query,
            answer=answer_text,
            abstained=abstained,
            citations=citations,
            retrieved_chunks=retrieved,
            latency_ms=round(elapsed_ms, 2),
        )
