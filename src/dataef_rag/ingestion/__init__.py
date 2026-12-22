"""Ingestion subpackage exports."""

from dataef_rag.ingestion.chunker import chunk_document
from dataef_rag.ingestion.loaders import (
    compute_sha256,
    detect_language,
    load_documents_from_paths,
    load_file,
    normalize_text,
)

__all__ = [
    "chunk_document",
    "compute_sha256",
    "detect_language",
    "load_documents_from_paths",
    "load_file",
    "normalize_text",
]
