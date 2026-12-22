"""Persistent ChromaDB vector store and BM25 lexical index with checksum tracking."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import chromadb
from rank_bm25 import BM25Okapi

from dataef_rag.indexing.embeddings import Embedder
from dataef_rag.schemas import (
    DocumentChunk,
    LanguageCode,
    RawDocument,
    SourceType,
    StorageConfig,
)

_LEXICAL_TOKEN_RE = re.compile(r"[\w\u1780-\u17FF]+")
_BM25_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "in", "is", "it", "of", "on", "or", "that", "the",
    "this", "to", "was", "were", "what", "when", "where", "which", "who",
    "why", "will", "with",
})


def _tokenize_for_bm25(text: str) -> list[str]:
    tokens = _LEXICAL_TOKEN_RE.findall(text.lower())
    filtered = [tok for tok in tokens if tok not in _BM25_STOPWORDS]
    if filtered:
        return filtered
    return tokens if tokens else [text.lower().strip() or "_empty_"]


def _doc_lineage_key(source_path: str, page_number: int | None) -> str:
    return f"{source_path}::p{page_number}" if page_number is not None else source_path


def _matches_filters(
    chunk: DocumentChunk,
    *,
    language: LanguageCode | None = None,
    source_type: SourceType | None = None,
    tags: list[str] | None = None,
) -> bool:
    if language is not None and chunk.metadata.language != language:
        return False
    if source_type is not None and chunk.metadata.source_type != source_type:
        return False
    if tags:
        chunk_tags = set(chunk.metadata.tags)
        if not chunk_tags.intersection(tags):
            return False
    return True


class HybridIndexStore:
    """Manages persistent ChromaDB vectors, BM25 lexical index, and document checksums."""

    def __init__(self, config: StorageConfig, embedder: Embedder) -> None:
        self.config = config
        self.embedder = embedder
        self.persist_dir = Path(config.persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=config.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        self._chunks_file = self.persist_dir / f"{config.collection_name}_chunks.json"
        self._manifest_file = self.persist_dir / f"{config.collection_name}_manifest.json"

        self._chunks_by_id: dict[str, DocumentChunk] = {}
        self._manifest: dict[str, dict[str, Any]] = {}
        self._bm25_chunk_ids: list[str] = []
        self._bm25: BM25Okapi | None = None

        self._load_local_state()

    def _load_local_state(self) -> None:
        if self._chunks_file.exists():
            raw_chunks = json.loads(self._chunks_file.read_text(encoding="utf-8"))
            self._chunks_by_id = {
                cid: DocumentChunk.model_validate(payload) for cid, payload in raw_chunks.items()
            }
        if self._manifest_file.exists():
            self._manifest = json.loads(self._manifest_file.read_text(encoding="utf-8"))
        self._rebuild_bm25()

    def _save_local_state(self) -> None:
        serialized_chunks = {
            cid: chunk.model_dump(mode="json") for cid, chunk in self._chunks_by_id.items()
        }
        self._chunks_file.write_text(
            json.dumps(serialized_chunks, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self._manifest_file.write_text(
            json.dumps(self._manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _rebuild_bm25(self) -> None:
        self._bm25_chunk_ids = list(self._chunks_by_id.keys())
        if not self._bm25_chunk_ids:
            self._bm25 = None
            return
        corpus = [
            _tokenize_for_bm25(self._chunks_by_id[cid].content) for cid in self._bm25_chunk_ids
        ]
        self._bm25 = BM25Okapi(corpus)

    def count(self) -> int:
        """Return total number of indexed chunks."""
        return len(self._chunks_by_id)

    def is_document_unchanged(self, doc: RawDocument) -> bool:
        """Return True if the exact document checksum is already indexed."""
        key = _doc_lineage_key(doc.metadata.source_path, doc.metadata.page_number)
        entry = self._manifest.get(key)
        return entry is not None and entry.get("checksum") == doc.metadata.checksum

    def upsert_document(self, doc: RawDocument, chunks: list[DocumentChunk]) -> tuple[bool, int]:
        """Upsert a document's chunks if new or modified; skip if checksum unchanged.

        Returns:
            Tuple of (was_indexed, num_chunks_written).
        """
        key = _doc_lineage_key(doc.metadata.source_path, doc.metadata.page_number)
        existing = self._manifest.get(key)
        if existing is not None and existing.get("checksum") == doc.metadata.checksum:
            return False, 0

        # Delete stale chunks if document was previously indexed with different content
        if existing is not None:
            old_chunk_ids: list[str] = existing.get("chunk_ids", [])
            if old_chunk_ids:
                self._collection.delete(ids=old_chunk_ids)
                for old_id in old_chunk_ids:
                    self._chunks_by_id.pop(old_id, None)

        if not chunks:
            self._manifest[key] = {"checksum": doc.metadata.checksum, "chunk_ids": []}
            self._rebuild_bm25()
            self._save_local_state()
            return True, 0

        texts = [c.content for c in chunks]
        embeddings = self.embedder.embed_documents(texts)
        ids = [c.chunk_id for c in chunks]
        metadatas = [
            {
                "doc_id": c.doc_id,
                "source_path": c.metadata.source_path,
                "source_type": c.metadata.source_type.value,
                "language": c.metadata.language,
                "page_number": c.metadata.page_number if c.metadata.page_number is not None else -1,
                "section_heading": c.section_heading or "",
                "tags": ",".join(c.metadata.tags),
            }
            for c in chunks
        ]

        self._collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        for chunk in chunks:
            self._chunks_by_id[chunk.chunk_id] = chunk

        self._manifest[key] = {
            "checksum": doc.metadata.checksum,
            "chunk_ids": ids,
        }
        self._rebuild_bm25()
        self._save_local_state()
        return True, len(chunks)

    def search_dense(
        self,
        query_text: str,
        top_k: int,
        *,
        language: LanguageCode | None = None,
        source_type: SourceType | None = None,
        tags: list[str] | None = None,
    ) -> list[tuple[DocumentChunk, float]]:
        """Perform dense vector similarity search in ChromaDB."""
        total = self.count()
        if total == 0:
            return []

        where_clauses: list[dict[str, Any]] = []
        if language is not None:
            where_clauses.append({"language": language})
        if source_type is not None:
            where_clauses.append({"source_type": source_type.value})

        where: dict[str, Any] | None = None
        if len(where_clauses) == 1:
            where = where_clauses[0]
        elif len(where_clauses) > 1:
            where = {"$and": where_clauses}

        query_vec = self.embedder.embed_query(query_text)
        fetch_k = min(total, max(top_k * 3, top_k))
        result = self._collection.query(
            query_embeddings=[query_vec],
            n_results=fetch_k,
            where=where,
        )

        ids_list = result.get("ids", [[]])[0]
        distances_list = result.get("distances", [[]])[0]

        hits: list[tuple[DocumentChunk, float]] = []
        for cid, dist in zip(ids_list, distances_list, strict=False):
            chunk = self._chunks_by_id.get(cid)
            if chunk is None:
                continue
            if not _matches_filters(chunk, language=language, source_type=source_type, tags=tags):
                continue
            # Chroma cosine distance is in [0, 2]; convert to similarity in [0, 1]
            similarity = max(0.0, 1.0 - float(dist))
            hits.append((chunk, similarity))
            if len(hits) >= top_k:
                break
        return hits

    def search_lexical(
        self,
        query_text: str,
        top_k: int,
        *,
        language: LanguageCode | None = None,
        source_type: SourceType | None = None,
        tags: list[str] | None = None,
    ) -> list[tuple[DocumentChunk, float]]:
        """Perform BM25 lexical search over indexed chunks."""
        if self._bm25 is None or not self._bm25_chunk_ids:
            return []

        tokens = _tokenize_for_bm25(query_text)
        scores = self._bm25.get_scores(tokens)
        scored_pairs = sorted(
            zip(self._bm25_chunk_ids, scores, strict=True),
            key=lambda item: float(item[1]),
            reverse=True,
        )

        hits: list[tuple[DocumentChunk, float]] = []
        for cid, raw_score in scored_pairs:
            score = float(raw_score)
            if score <= 0.0:
                continue
            chunk = self._chunks_by_id.get(cid)
            if chunk is None:
                continue
            if not _matches_filters(chunk, language=language, source_type=source_type, tags=tags):
                continue
            hits.append((chunk, score))
            if len(hits) >= top_k:
                break
        return hits
