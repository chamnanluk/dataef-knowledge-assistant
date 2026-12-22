"""Dense, lexical, and 1-based Reciprocal Rank Fusion (RRF) hybrid retriever."""

from __future__ import annotations

from dataef_rag.indexing.store import HybridIndexStore
from dataef_rag.schemas import (
    DocumentChunk,
    RetrievalConfig,
    RetrievalMode,
    RetrievalQuery,
    RetrievedChunk,
)


class HybridRetriever:
    """Retrieves relevant chunks using dense, lexical, or RRF hybrid ranking."""

    def __init__(self, store: HybridIndexStore, config: RetrievalConfig) -> None:
        self.store = store
        self.config = config

    def retrieve(self, query: RetrievalQuery) -> list[RetrievedChunk]:
        """Execute retrieval for a validated RetrievalQuery."""
        if self.store.count() == 0:
            return []

        mode = query.mode
        top_k = query.top_k
        min_score = max(query.min_score, 0.0)

        if mode == RetrievalMode.DENSE:
            raw_hits = self.store.search_dense(
                query.query,
                top_k=top_k,
                language=query.language_filter,
                source_type=query.source_type_filter,
                tags=query.tag_filter,
            )
            return [
                RetrievedChunk(
                    chunk=chunk,
                    score=score,
                    rank=idx,
                    retriever_source="dense",
                )
                for idx, (chunk, score) in enumerate(raw_hits, start=1)
                if score >= min_score
            ]

        if mode == RetrievalMode.LEXICAL:
            raw_hits = self.store.search_lexical(
                query.query,
                top_k=top_k,
                language=query.language_filter,
                source_type=query.source_type_filter,
                tags=query.tag_filter,
            )
            return [
                RetrievedChunk(
                    chunk=chunk,
                    score=score,
                    rank=idx,
                    retriever_source="lexical",
                )
                for idx, (chunk, score) in enumerate(raw_hits, start=1)
                if score >= min_score
            ]

        # Hybrid RRF (1-based rank fusion)
        fetch_k = max(top_k * 3, 15)
        dense_hits = self.store.search_dense(
            query.query,
            top_k=fetch_k,
            language=query.language_filter,
            source_type=query.source_type_filter,
            tags=query.tag_filter,
        )
        lexical_hits = self.store.search_lexical(
            query.query,
            top_k=fetch_k,
            language=query.language_filter,
            source_type=query.source_type_filter,
            tags=query.tag_filter,
        )

        rrf_scores: dict[str, float] = {}
        chunks_by_id: dict[str, DocumentChunk] = {}
        rrf_k = self.config.rrf_k

        for rank_1based, (chunk, _score) in enumerate(dense_hits, start=1):
            chunks_by_id[chunk.chunk_id] = chunk
            rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0.0) + (
                1.0 / (rrf_k + rank_1based)
            )

        for rank_1based, (chunk, _score) in enumerate(lexical_hits, start=1):
            chunks_by_id[chunk.chunk_id] = chunk
            rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0.0) + (
                1.0 / (rrf_k + rank_1based)
            )

        fused = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)
        results: list[RetrievedChunk] = []
        for rank_1based, (cid, score) in enumerate(fused, start=1):
            if score < min_score:
                continue
            results.append(
                RetrievedChunk(
                    chunk=chunks_by_id[cid],
                    score=score,
                    rank=rank_1based,
                    retriever_source="hybrid",
                )
            )
            if len(results) >= top_k:
                break
        return results
