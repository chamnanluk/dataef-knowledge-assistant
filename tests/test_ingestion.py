"""Unit tests for document loaders, Unicode NFC normalization, and chunking."""

from __future__ import annotations

import unicodedata
from pathlib import Path

from dataef_rag.ingestion.chunker import chunk_document
from dataef_rag.ingestion.loaders import (
    load_documents_from_paths,
    load_file,
    normalize_text,
)
from dataef_rag.schemas import ChunkingConfig, SourceType


def test_unicode_nfc_normalization_and_khmer_detection(tmp_path: Path) -> None:
    # Decomposed Khmer-like sequence / NFD + CRLF normalization
    nfd_text = unicodedata.normalize("NFD", "គោលនយោបាយទិន្នន័យ\r\n\r\nការគ្រប់គ្រងឯកសារ")
    txt_file = tmp_path / "khmer_policy.txt"
    txt_file.write_text(nfd_text, encoding="utf-8")

    docs = load_file(txt_file)
    assert len(docs) == 1
    doc = docs[0]
    assert doc.metadata.language == "km"
    assert doc.metadata.source_type == SourceType.TEXT
    assert doc.content == normalize_text(nfd_text)
    assert unicodedata.is_normalized("NFC", doc.content)


def test_markdown_frontmatter_and_heading_chunking(tmp_path: Path) -> None:
    md_path = tmp_path / "sop.md"
    md_path.write_text(
        """---
title: Data Retention SOP
language: en
tags:
  - governance
  - retention
---
# Overview
DataEF requires all datasets to be classified before ingestion.

## Retention Schedule
Public datasets are retained for 36 months. Synthetic test data is purged quarterly.
"""
        + ("Additional governance detail. " * 20),
        encoding="utf-8",
    )

    docs = load_file(md_path)
    assert len(docs) == 1
    doc = docs[0]
    assert doc.metadata.title == "Data Retention SOP"
    assert doc.metadata.tags == ["governance", "retention"]

    chunks = chunk_document(doc, ChunkingConfig(chunk_size=150, chunk_overlap=30))
    assert len(chunks) >= 3
    assert chunks[0].section_heading == "Overview"
    assert any(c.section_heading == "Retention Schedule" for c in chunks)
    for idx, ch in enumerate(chunks):
        assert ch.chunk_index == idx
        assert ch.chunk_id == f"{doc.doc_id}:{idx}"
        assert ch.end_char > ch.start_char


def test_yaml_and_directory_loading_idempotent_checksum(tmp_path: Path) -> None:
    yml_path = tmp_path / "faq.yaml"
    yml_path.write_text(
        "title: FAQ\ntags: [faq]\nentries:\n  - q: What is DataEF?\n    a: A knowledge assistant.\n",
        encoding="utf-8",
    )
    docs_first = load_documents_from_paths([tmp_path])
    docs_second = load_documents_from_paths([tmp_path])
    assert len(docs_first) == 1
    assert docs_first[0].doc_id == docs_second[0].doc_id
    assert docs_first[0].metadata.checksum == docs_second[0].metadata.checksum
