"""Document loaders with Unicode NFC normalization and SHA-256 lineage."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from pathlib import Path

import yaml
from pypdf import PdfReader

from dataef_rag.schemas import DocumentMetadata, LanguageCode, RawDocument, SourceType

SUPPORTED_EXTENSIONS: dict[str, SourceType] = {
    ".md": SourceType.MARKDOWN,
    ".markdown": SourceType.MARKDOWN,
    ".txt": SourceType.TEXT,
    ".yaml": SourceType.YAML,
    ".yml": SourceType.YAML,
    ".pdf": SourceType.PDF,
}

_KHMER_CHAR_RE = re.compile(r"[\u1780-\u17FF\u19E0-\u19FF]")
_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_MD_TITLE_RE = re.compile(r"^#\s+(.+)$", re.MULTILINE)


def normalize_text(text: str) -> str:
    """Normalize text to Unicode NFC with standardized newlines."""
    nfc = unicodedata.normalize("NFC", text)
    unified = nfc.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in unified.split("\n")]
    return "\n".join(lines).strip()


def detect_language(text: str) -> LanguageCode:
    """Detect whether text is primarily Khmer ('km') or English ('en')."""
    khmer_count = len(_KHMER_CHAR_RE.findall(text))
    return "km" if khmer_count >= 3 else "en"


def compute_sha256(text: str) -> str:
    """Compute deterministic SHA-256 hex digest of normalized UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _extract_markdown_frontmatter(raw_text: str) -> tuple[dict, str]:
    match = _FRONTMATTER_RE.match(raw_text)
    if not match:
        return {}, raw_text
    try:
        parsed = yaml.safe_load(match.group(1))
        meta = parsed if isinstance(parsed, dict) else {}
    except yaml.YAMLError:
        meta = {}
    return meta, raw_text[match.end() :]


def _build_raw_doc(
    *,
    source_path: str,
    source_type: SourceType,
    content: str,
    language: LanguageCode | None = None,
    title: str | None = None,
    page_number: int | None = None,
    tags: list[str] | None = None,
) -> RawDocument:
    normalized = normalize_text(content)
    checksum = compute_sha256(normalized)
    doc_id = checksum[:16] if page_number is None else f"{checksum[:16]}_p{page_number}"
    resolved_lang: LanguageCode = language or detect_language(normalized)
    metadata = DocumentMetadata(
        source_path=source_path,
        source_type=source_type,
        language=resolved_lang,
        title=title,
        page_number=page_number,
        tags=tags or [],
        checksum=checksum,
    )
    return RawDocument(doc_id=doc_id, content=normalized, metadata=metadata)


def load_file(path: str | Path) -> list[RawDocument]:
    """Load a single supported file into one or more normalized RawDocuments."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file extension '{suffix}' for {file_path}")

    source_type = SUPPORTED_EXTENSIONS[suffix]
    source_str = str(file_path)

    if source_type == SourceType.PDF:
        reader = PdfReader(str(file_path))
        docs: list[RawDocument] = []
        for idx, page in enumerate(reader.pages, start=1):
            extracted = normalize_text(page.extract_text() or "")
            if not extracted:
                continue
            docs.append(
                _build_raw_doc(
                    source_path=source_str,
                    source_type=source_type,
                    content=extracted,
                    title=file_path.stem,
                    page_number=idx,
                )
            )
        return docs

    raw_text = file_path.read_text(encoding="utf-8")
    if source_type == SourceType.MARKDOWN:
        fm, body = _extract_markdown_frontmatter(raw_text)
        normalized_body = normalize_text(body)
        if not normalized_body:
            return []
        title = fm.get("title")
        if not title:
            title_match = _MD_TITLE_RE.search(normalized_body)
            title = title_match.group(1).strip() if title_match else file_path.stem
        lang = fm.get("language") if fm.get("language") in ("en", "km") else None
        raw_tags = fm.get("tags", [])
        tags = [str(t) for t in raw_tags] if isinstance(raw_tags, list) else []
        return [
            _build_raw_doc(
                source_path=source_str,
                source_type=source_type,
                content=normalized_body,
                language=lang,
                title=str(title) if title else None,
                tags=tags,
            )
        ]

    if source_type == SourceType.YAML:
        parsed = yaml.safe_load(raw_text)
        normalized = normalize_text(raw_text)
        if not normalized:
            return []
        title = file_path.stem
        lang: LanguageCode | None = None
        tags: list[str] = []
        if isinstance(parsed, dict):
            if parsed.get("title"):
                title = str(parsed["title"])
            if parsed.get("language") in ("en", "km"):
                lang = parsed["language"]
            if isinstance(parsed.get("tags"), list):
                tags = [str(t) for t in parsed["tags"]]
        return [
            _build_raw_doc(
                source_path=source_str,
                source_type=source_type,
                content=normalized,
                language=lang,
                title=title,
                tags=tags,
            )
        ]

    # Plain text
    normalized = normalize_text(raw_text)
    if not normalized:
        return []
    return [
        _build_raw_doc(
            source_path=source_str,
            source_type=source_type,
            content=normalized,
            title=file_path.stem,
        )
    ]


def load_documents_from_paths(paths: list[str | Path]) -> list[RawDocument]:
    """Recursively load all supported documents from a list of files or directories."""
    discovered: list[Path] = []
    for raw_path in paths:
        path = Path(raw_path)
        if not path.exists():
            raise FileNotFoundError(f"Ingestion path not found: {path}")
        if path.is_file():
            if path.suffix.lower() in SUPPORTED_EXTENSIONS:
                discovered.append(path)
        else:
            for candidate in sorted(path.rglob("*")):
                if candidate.is_file() and candidate.suffix.lower() in SUPPORTED_EXTENSIONS:
                    discovered.append(candidate)

    documents: list[RawDocument] = []
    for file_path in discovered:
        documents.extend(load_file(file_path))
    return documents
