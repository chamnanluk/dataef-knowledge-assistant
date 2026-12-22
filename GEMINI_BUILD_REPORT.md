# DataEF Knowledge Assistant — Project Audit & End-to-End Gemini Build Specification

> [!IMPORTANT]
> This document serves two purposes:
> 1. **Current State Audit**: An exact inventory of what already exists in `/home/halliday/projects/dataef-knowledge-assistant` and critical packaging details discovered during inspection.
> 2. **End-to-End Build Specification for Gemini**: A complete architectural blueprint, phased TDD implementation plan, and copy-paste Master Prompt so Gemini can build `dataef-knowledge-assistant` (`dataef_rag`) from scaffold to production-ready system.

---

## 1. Current State Audit ("What We Have Right Now")

The project has been initialized as a modern Python `3.12` package managed by **`uv`** (`uv_build` backend), with foundational validation and configuration libraries (`pydantic` v2 and `pyyaml`) and a test runner (`pytest`) already locked in `uv.lock`.

### 1.1 Existing Repository Layout

```text
dataef-knowledge-assistant/
├── .git/                                      # Initialized Git repo (branch: master, 0 commits yet)
├── .gitignore                                 # Python ignores (__pycache__, build, dist, .venv, etc.)
├── .python-version                            # Pinned to Python 3.12.3
├── .venv/                                     # Active uv virtual environment
├── pyproject.toml                             # Project metadata, dependencies, script entrypoint, uv_build
├── uv.lock                                    # Locked dependency graph (pydantic 2.14+, pyyaml 6.0+, pytest 9.2+)
├── README.md                                  # Empty placeholder (0 bytes)
├── src/
│   ├── dataef_knowledge_assistant/
│   │   └── __init__.py                        # Default CLI entrypoint: main() -> prints greeting (57 bytes)
│   └── dataef_rag/
│       ├── __init__.py                        # Empty placeholder for core RAG engine exports (0 bytes)
│       └── schemas.py                         # Empty placeholder for Pydantic v2 data schemas (0 bytes)
└── tests/
    └── test_schemas.py                        # Empty placeholder for schema unit tests (0 bytes)
```

### 1.2 Installed Dependencies & Toolchain (`pyproject.toml`)

| Category | Tool / Package | Version Constraint | Current Role |
| :--- | :--- | :--- | :--- |
| **Runtime** | Python | `>=3.12` (`3.12.3`) | Core language runtime |
| **Build & Env** | `uv` / `uv_build` | `>=0.13.15,<0.14.0` | Package manager, virtualenv, and build backend |
| **Validation** | `pydantic` | `>=2.14.4` | Strict data contracts, RAG schemas, config models |
| **Configuration** | `pyyaml` | `>=6.0.5` | YAML pipeline configuration & evaluation datasets |
| **Testing (Dev)** | `pytest` | `>=9.2.0` | Unit & integration test suite |

### 1.3 Key Technical Findings & Immediate Fixes Needed

> [!WARNING]
> **Dual-Package `uv_build` Configuration Gap**: `pyproject.toml` defines `name = "dataef-knowledge-assistant"`, which causes `uv_build` by default to package only `src/dataef_knowledge_assistant/`. Because the core RAG library lives in `src/dataef_rag/`, Gemini **must** configure `[tool.uv.build-backend]` with `module-name = ["dataef_knowledge_assistant", "dataef_rag"]` in `pyproject.toml` during Phase 0 so `import dataef_rag` resolves cleanly in `pytest`, CLI runs, and editable installs.

1. **Clear Intent in Scaffold**: Creating `src/dataef_rag/schemas.py`, `tests/test_schemas.py`, `pydantic`, and `pyyaml` establishes a **schema-first, YAML-configured, test-driven RAG architecture** where `dataef_rag` is the core engine and `dataef_knowledge_assistant` is the application/CLI wrapper.
2. **Placeholder Files Ready for Implementation**: `README.md`, `src/dataef_rag/__init__.py`, `src/dataef_rag/schemas.py`, and `tests/test_schemas.py` are `0 bytes` and ready to be populated starting in Phase 1.

---

## 2. Target End-to-End Architecture

Gemini should build **DataEF Knowledge Assistant** as a modular, production-grade Retrieval-Augmented Generation (RAG) system driven by declarative YAML configuration and strict Pydantic v2 contracts.

```mermaid
flowchart LR
    subgraph Sources["Knowledge Sources"]
        DOCS["Markdown / TXT / PDF / YAML"]
    end

    subgraph Ingestion["1. Ingestion Pipeline (dataef_rag.ingestion)"]
        LOAD["Document Loaders & Unicode Normalizer"]
        CHUNK["Heading & Token-Aware Chunker + SHA-256 IDs"]
        LOAD --> CHUNK
    end

    subgraph Indexing["2. Hybrid Storage (dataef_rag.indexing)"]
        EMB["Embedding Provider (Gemini / Local / Mock)"]
        VEC["Persistent Vector Store (ChromaDB)"]
        BM25["Lexical Index (BM25)"]
        CHUNK --> EMB --> VEC
        CHUNK --> BM25
    end

    subgraph Retrieval["3. Hybrid Retrieval (dataef_rag.retrieval)"]
        QRY["RetrievalQuery Schema"]
        RRF["Reciprocal Rank Fusion (RRF) + Score Filter"]
        QRY --> VEC
        QRY --> BM25
        VEC --> RRF
        BM25 --> RRF
    end

    subgraph Generation["4. Grounded Generation (dataef_rag.generation)"]
        PROMPT["Grounded System Prompt + Context Builder"]
        LLM["Gemini LLM / Configurable Provider"]
        ANS["AnswerResponse + Inline Citations + Abstention"]
        RRF --> PROMPT --> LLM --> ANS
    end

    subgraph Interfaces["5. Interfaces & Evaluation"]
        CLI["CLI (dataef-knowledge-assistant)"]
        API["FastAPI REST Service (/v1/ingest, /v1/query)"]
        EVAL["Offline Eval Suite (Hit@K, MRR, Faithfulness)"]
    end

    DOCS --> LOAD
    ANS --> CLI
    ANS --> API
    ANS --> EVAL
```

### 2.1 Target Directory Structure (End-State)

```text
dataef-knowledge-assistant/
├── configs/
│   └── default.yaml                           # Declarative pipeline settings (models, chunking, retrieval)
├── data/
│   ├── sample_docs/                           # Sample Markdown/YAML knowledge base for smoke tests
│   └── eval/
│       └── golden_qa.yaml                     # Golden Q&A benchmark dataset
├── src/
│   ├── dataef_knowledge_assistant/
│   │   ├── __init__.py                        # Entrypoint wiring
│   │   └── cli.py                             # CLI subcommands: ingest, ask, serve, eval
│   └── dataef_rag/
│       ├── __init__.py                        # Public package exports
│       ├── schemas.py                         # All Pydantic v2 domain, config, API & eval schemas
│       ├── config.py                          # YAML + env loader returning validated RAGConfig
│       ├── ingestion/
│       │   ├── __init__.py
│       │   ├── loaders.py                     # .md, .txt, .yaml, .pdf loaders + Unicode NFC normalization
│       │   └── chunker.py                     # Deterministic heading/recursive chunker with overlap
│       ├── indexing/
│       │   ├── __init__.py
│       │   ├── embeddings.py                  # Embedder protocol + GeminiEmbedder + DeterministicMockEmbedder
│       │   └── store.py                       # Persistent ChromaDB vector store + BM25 lexical index
│       ├── retrieval/
│       │   ├── __init__.py
│       │   └── retriever.py                   # Dense, BM25, and Hybrid (RRF) retrieval + metadata filters
│       ├── generation/
│       │   ├── __init__.py
│       │   ├── prompts.py                     # Citation-enforcing prompt templates & abstention rules
│       │   └── generator.py                   # LLM client protocol + GeminiGenerator + MockGenerator
│       ├── pipeline.py                        # End-to-end KnowledgeAssistantPipeline orchestrator
│       ├── evaluation/
│       │   ├── __init__.py
│       │   └── evaluator.py                   # Retrieval (Hit@K, MRR) & citation verification metrics
│       └── api/
│           ├── __init__.py
│           └── app.py                         # FastAPI app (/health, /v1/ingest, /v1/query)
├── tests/
│   ├── conftest.py                            # Shared fixtures, temp dirs, mock embedder/generator
│   ├── test_schemas.py                        # Schema validation, serialization & config tests
│   ├── test_ingestion.py                      # Loader, normalization, hashing & chunking tests
│   ├── test_retrieval.py                      # Vector, BM25 & RRF hybrid retrieval tests
│   ├── test_pipeline.py                       # End-to-end ingest -> ask -> citation & abstention tests
│   ├── test_evaluation.py                     # Hit@K / MRR metric computation tests
│   └── test_api.py                            # FastAPI TestClient endpoint tests
├── .env.example                               # GEMINI_API_KEY and DATAEF_CONFIG_PATH template
├── pyproject.toml                             # Updated build config + runtime/dev dependencies
└── README.md                                  # Complete setup, architecture, CLI, and API guide
```

---

## 3. Core Component Specifications

### 3.1 Schema Contracts (`src/dataef_rag/schemas.py`)
All data moving across pipeline boundaries must use frozen or strictly validated Pydantic v2 models (`ConfigDict(extra="forbid")`):
- **Document & Chunk Models**:
  - `SourceType` (`StrEnum`: `markdown`, `text`, `yaml`, `pdf`)
  - `DocumentMetadata`: `source_path: str`, `source_type: SourceType`, `title: str | None`, `tags: list[str]`, `checksum: str`, `created_at: datetime`
  - `RawDocument`: `doc_id: str`, `content: str`, `metadata: DocumentMetadata`
  - `DocumentChunk`: `chunk_id: str`, `doc_id: str`, `content: str`, `chunk_index: int`, `start_char: int`, `end_char: int`, `section_heading: str | None`, `metadata: DocumentMetadata`
- **Retrieval & Generation Models**:
  - `RetrievalMode` (`StrEnum`: `dense`, `lexical`, `hybrid`)
  - `RetrievalQuery`: `query: str` (non-empty stripped), `top_k: int = Field(default=5, ge=1, le=50)`, `mode: RetrievalMode = RetrievalMode.HYBRID`, `min_score: float = Field(default=0.0, ge=0.0)`, `tag_filter: list[str] | None = None`
  - `RetrievedChunk`: `chunk: DocumentChunk`, `score: float`, `rank: int`, `retriever_source: str`
  - `Citation`: `chunk_id: str`, `doc_id: str`, `source_path: str`, `section_heading: str | None`, `quote: str`
  - `AnswerResponse`: `query: str`, `answer: str`, `abstained: bool`, `citations: list[Citation]`, `retrieved_chunks: list[RetrievedChunk]`, `latency_ms: float`
- **Configuration Models**:
  - `ChunkingConfig` (`chunk_size: int = 800`, `chunk_overlap: int = 120` with model validator ensuring `chunk_overlap < chunk_size`)
  - `EmbeddingConfig` (`provider: Literal["gemini", "mock"] = "gemini"`, `model_name: str = "gemini-embedding-001"`, `batch_size: int = 32`)
  - `StorageConfig` (`persist_dir: Path = Path(".dataef_store")`, `collection_name: str = "dataef_knowledge"`)
  - `RetrievalConfig` (`mode: RetrievalMode = RetrievalMode.HYBRID`, `top_k: int = 5`, `rrf_k: int = 60`, `min_score: float = 0.01`)
  - `GenerationConfig` (`provider: Literal["gemini", "mock"] = "gemini"`, `model_name: str = "gemini-2.5-flash"`, `temperature: float = 0.1`, `max_output_tokens: int = 1024`)
  - `RAGConfig`: Root configuration composing all sub-configs.

### 3.2 YAML Configuration (`src/dataef_rag/config.py` & `configs/default.yaml`)
- Load YAML via `yaml.safe_load`, allow environment variable overrides (`DATAEF_CONFIG_PATH`, `GEMINI_API_KEY`, `DATAEF_PERSIST_DIR`), and validate into `RAGConfig`.

### 3.3 Ingestion & Chunking (`src/dataef_rag/ingestion/`)
- Normalize text with `unicodedata.normalize("NFC", text)` and standardize line endings so multilingual text (including English and Khmer scripts) never splits mid-codepoint or corrupts diacritics.
- Compute deterministic `doc_id` and `checksum` via SHA-256 so re-ingesting unchanged files is idempotent (updates modified documents, skips unchanged ones).
- Split Markdown by headings (`#`, `##`, `###`) first, preserving `section_heading`, then recursively split oversized sections by paragraphs/sentences/characters respecting `chunk_size` and `chunk_overlap`.

### 3.4 Embeddings & Hybrid Retrieval (`indexing/` & `retrieval/`)
- Define a `Protocol` `Embedder` with `embed_documents(texts: list[str]) -> list[list[float]]` and `embed_query(text: str) -> list[float]`.
- Implement `GeminiEmbedder` using the official `google-genai` SDK (`google.genai.Client`) and `DeterministicHashEmbedder` (unit-norm hash vectors) so tests and local CI run offline without API keys.
- Persist dense vectors + metadata in **ChromaDB** (`chromadb.PersistentClient`) alongside a serialized **BM25** lexical index (`rank-bm25`) stored in `persist_dir`.
- Fuse dense and lexical rankings using **Reciprocal Rank Fusion (RRF)**:
  $$\text{RRF}(d) = \sum_{r \in \{\text{dense}, \text{lexical}\}} \frac{1}{k + \text{rank}_r(d)}$$

### 3.5 Grounded Generation (`src/dataef_rag/generation/`)
- Format retrieved chunks with explicit source tags `[chunk_id | source_path | section_heading]`.
- Instruct the model to answer **strictly** from retrieved evidence, emit structured citations matching valid `chunk_id`s, and set `abstained = True` with a clear explanation when retrieved chunks are empty or insufficient to answer the question.
- Strip or reject any hallucinated citation IDs that do not exist in the `retrieved_chunks` set.

### 3.6 CLI, FastAPI & Evaluation
- **CLI** (`dataef-knowledge-assistant` via `argparse` or `typer`):
  - `ingest <path> [--config configs/default.yaml]`
  - `ask "<question>" [--top-k 5] [--mode hybrid] [--json]`
  - `eval [--dataset data/eval/golden_qa.yaml]`
  - `serve [--host 0.0.0.0] [--port 8000]`
- **FastAPI** (`src/dataef_rag/api/app.py`):
  - `GET /health` -> status, collection count, active providers
  - `POST /v1/ingest` -> ingests directory/files and returns document & chunk counts
  - `POST /v1/query` -> accepts `RetrievalQuery`, returns `AnswerResponse`
- **Evaluation** (`src/dataef_rag/evaluation/evaluator.py`):
  - Evaluates `golden_qa.yaml` entries (`question`, `expected_sources`, `expected_keywords`) computing **Hit@K**, **MRR (Mean Reciprocal Rank)**, and **Citation Validity Rate**.

---

## 4. Phased Implementation Plan (TDD Execution Order)

| Phase | Milestone | Files Created / Updated | Verification Gate |
| :--- | :--- | :--- | :--- |
| **Phase 0** | Packaging & Dependencies | `pyproject.toml`, `.env.example`, `configs/default.yaml` | `uv sync` succeeds; `uv run python -c "import dataef_rag"` exits 0 |
| **Phase 1** | Schemas & YAML Config | `src/dataef_rag/schemas.py`, `src/dataef_rag/config.py`, `tests/test_schemas.py` | `uv run pytest tests/test_schemas.py` passes 100% |
| **Phase 2** | Document Ingestion & Chunking | `src/dataef_rag/ingestion/loaders.py`, `chunker.py`, `tests/test_ingestion.py` | `uv run pytest tests/test_ingestion.py` passes (incl. idempotency & overlap) |
| **Phase 3** | Embeddings & Hybrid Store | `src/dataef_rag/indexing/*`, `src/dataef_rag/retrieval/*`, `tests/test_retrieval.py` | `uv run pytest tests/test_retrieval.py` passes (Dense, BM25, RRF fusion) |
| **Phase 4** | Grounded Generation & Pipeline | `src/dataef_rag/generation/*`, `src/dataef_rag/pipeline.py`, `tests/test_pipeline.py` | `uv run pytest tests/test_pipeline.py` passes (citations + abstention) |
| **Phase 5** | CLI & FastAPI Service | `src/dataef_knowledge_assistant/cli.py`, `src/dataef_rag/api/app.py`, `tests/test_api.py` | CLI commands work end-to-end; `uv run pytest tests/test_api.py` passes |
| **Phase 6** | Evaluation, Sample Corpus & Docs | `src/dataef_rag/evaluation/*`, `data/*`, `tests/test_evaluation.py`, `README.md` | Full `uv run pytest` passes; `eval` subcommand outputs Hit@K & MRR report |

### Required Dependencies to Add in Phase 0

```bash
uv add google-genai chromadb rank-bm25 pypdf fastapi "uvicorn[standard]" typer
uv add --dev httpx ruff
```

And add to `pyproject.toml`:

```toml
[tool.uv.build-backend]
module-name = ["dataef_knowledge_assistant", "dataef_rag"]
```

---

## 5. Copy-Paste Master Prompt for Gemini

> [!TIP]
> Copy the prompt block below and send it directly to Gemini (in Gemini CLI, Antigravity, or AI Studio) inside `/home/halliday/projects/dataef-knowledge-assistant` to build the entire project end-to-end.

```markdown
You are a Senior AI Systems Engineer tasked with building the `dataef-knowledge-assistant` (`dataef_rag`) repository end-to-end in Python 3.12 using `uv`.

First, read `GEMINI_BUILD_REPORT.md` and `pyproject.toml` in the repository root. Respect everything already scaffolded (`uv`, `pydantic>=2.14.4`, `pyyaml>=6.0.5`, `pytest>=9.2.0`, `src/dataef_rag/schemas.py`, `tests/test_schemas.py`, and `src/dataef_knowledge_assistant/`).

Execute the build strictly end-to-end through Phases 0 to 6 as specified in `GEMINI_BUILD_REPORT.md`:

1. **Phase 0 (Packaging & Dependencies)**:
   - Update `pyproject.toml` with `[tool.uv.build-backend]` setting `module-name = ["dataef_knowledge_assistant", "dataef_rag"]` and wire `dataef-knowledge-assistant = "dataef_knowledge_assistant.cli:app"`.
   - Install runtime dependencies (`google-genai`, `chromadb`, `rank-bm25`, `pypdf`, `fastapi`, `uvicorn[standard]`, `typer`) and dev dependencies (`httpx`, `ruff`) via `uv add`.
   - Create `.env.example` and `configs/default.yaml`.

2. **Phase 1 (Schemas & YAML Config — TDD)**:
   - Implement complete Pydantic v2 schemas in `src/dataef_rag/schemas.py` and YAML/env config loader in `src/dataef_rag/config.py`.
   - Write thorough unit tests in `tests/test_schemas.py` covering valid models, invalid boundary values (`chunk_overlap >= chunk_size`, empty queries, invalid `top_k`), and YAML loading. Run `uv run pytest tests/test_schemas.py`.

3. **Phase 2 (Ingestion & Chunking — TDD)**:
   - Implement `.md`, `.txt`, `.yaml`, and `.pdf` loaders with Unicode NFC normalization and SHA-256 checksums in `src/dataef_rag/ingestion/loaders.py`.
   - Implement heading-aware recursive chunking with character offsets and overlap in `src/dataef_rag/ingestion/chunker.py`.
   - Verify with `tests/test_ingestion.py`.

4. **Phase 3 (Embeddings, Storage & Hybrid RRF Retrieval — TDD)**:
   - Implement `Embedder` protocol, `GeminiEmbedder` (`google-genai` SDK), and `DeterministicHashEmbedder` (for offline testing) in `src/dataef_rag/indexing/embeddings.py`.
   - Implement persistent ChromaDB vector storage + persisted BM25 lexical index with idempotent document upsert/skip by checksum in `src/dataef_rag/indexing/store.py`.
   - Implement Dense, Lexical, and Hybrid Reciprocal Rank Fusion (RRF) retrieval in `src/dataef_rag/retrieval/retriever.py`.
   - Verify with `tests/test_retrieval.py`.

5. **Phase 4 (Grounded Generation & Pipeline Orchestrator — TDD)**:
   - Implement grounded citation prompts, hallucinated-citation filtering, and low-evidence abstention in `src/dataef_rag/generation/`. Include both `GeminiGenerator` and `MockGenerator`.
   - Build `KnowledgeAssistantPipeline` in `src/dataef_rag/pipeline.py`.
   - Verify end-to-end flows in `tests/test_pipeline.py`.

6. **Phase 5 (CLI & FastAPI Server — TDD)**:
   - Implement Typer CLI (`ingest`, `ask`, `eval`, `serve`) in `src/dataef_knowledge_assistant/cli.py`.
   - Implement FastAPI service (`/health`, `POST /v1/ingest`, `POST /v1/query`) in `src/dataef_rag/api/app.py`.
   - Verify with `tests/test_api.py` using FastAPI `TestClient`.

7. **Phase 6 (Evaluation Harness, Sample Knowledge Base & Documentation)**:
   - Implement retrieval & citation metrics (`Hit@K`, `MRR`, `CitationValidityRate`) in `src/dataef_rag/evaluation/evaluator.py` with `tests/test_evaluation.py`.
   - Populate `data/sample_docs/` (3+ realistic Markdown/YAML documents) and `data/eval/golden_qa.yaml` (5+ benchmark questions).
   - Write comprehensive documentation in `README.md`.

**Acceptance Rules**:
- Run `uv run pytest` after EVERY phase and fix any failure before advancing.
- All unit and integration tests MUST pass offline without requiring a live `GEMINI_API_KEY` by using the deterministic mock embedder/generator fixtures, while supporting real Gemini embeddings and generation automatically when `GEMINI_API_KEY` is set.
- Run `uv run ruff check src tests` and a full CLI smoke test (`ingest`, `ask`, `eval` using `--config`) before finishing.
```
