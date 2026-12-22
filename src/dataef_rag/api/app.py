"""FastAPI REST service for dataef_rag."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse

from dataef_rag.api.ui import UI_HTML
from dataef_rag.config import load_config
from dataef_rag.ingestion.loaders import SUPPORTED_EXTENSIONS
from dataef_rag.pipeline import KnowledgeAssistantPipeline
from dataef_rag.schemas import (
    AnswerResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    MCPIngestRequest,
    RAGConfig,
    RetrievalQuery,
)


def create_app(
    config: RAGConfig | None = None,
    pipeline: KnowledgeAssistantPipeline | None = None,
) -> FastAPI:
    """Create a configured FastAPI application with lazy pipeline initialization."""
    app = FastAPI(
        title="DataEF Knowledge Assistant API",
        version="0.1.0",
        description="Local-first bilingual (EN/KM) RAG API with hybrid retrieval and citations.",
    )
    state: dict[str, KnowledgeAssistantPipeline | None] = {"pipeline": pipeline}

    def get_pipeline() -> KnowledgeAssistantPipeline:
        if state["pipeline"] is None:
            resolved_cfg = config or load_config()
            state["pipeline"] = KnowledgeAssistantPipeline(resolved_cfg)
        return state["pipeline"]

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def root() -> HTMLResponse:
        return HTMLResponse(content=UI_HTML)

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        pipe = get_pipeline()
        return HealthResponse(
            status="ok",
            collection_count=pipe.store.count(),
            embedding_provider=pipe.config.embedding.provider,
            generation_provider=pipe.config.generation.provider,
        )

    @app.post("/v1/ingest", response_model=IngestResponse)
    def ingest(payload: IngestRequest) -> IngestResponse:
        pipe = get_pipeline()
        try:
            return pipe.ingest(payload.paths)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/v1/upload", response_model=IngestResponse)
    async def upload(files: Annotated[list[UploadFile], File(...)]) -> IngestResponse:
        """Upload one or more supported files and immediately ingest them."""
        if not files:
            raise HTTPException(status_code=400, detail="No files provided.")

        pipe = get_pipeline()
        uploads_dir = Path(pipe.config.storage.persist_dir) / "uploads"
        uploads_dir.mkdir(parents=True, exist_ok=True)

        saved_paths: list[Path] = []
        for upload_file in files:
            raw_name = upload_file.filename or ""
            safe_name = Path(raw_name).name
            if not safe_name:
                raise HTTPException(status_code=400, detail="Uploaded file is missing a filename.")
            suffix = Path(safe_name).suffix.lower()
            if suffix not in SUPPORTED_EXTENSIONS:
                supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported file type '{suffix}' for '{safe_name}'. Supported: {supported}",
                )
            content = await upload_file.read()
            if not content:
                raise HTTPException(status_code=400, detail=f"Uploaded file '{safe_name}' is empty.")
            dest = uploads_dir / safe_name
            dest.write_bytes(content)
            saved_paths.append(dest)

        return pipe.ingest(saved_paths)

    @app.post("/v1/ingest/mcp", response_model=IngestResponse)
    def ingest_mcp(payload: MCPIngestRequest) -> IngestResponse:
        """Fetch documents from KhmerCosmos MCP and persist them into the local store."""
        pipe = get_pipeline()
        try:
            return pipe.ingest_mcp(payload.query, top_k=payload.top_k)
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/query", response_model=AnswerResponse)
    def query(payload: RetrievalQuery) -> AnswerResponse:
        pipe = get_pipeline()
        return pipe.ask(payload)

    return app


app = create_app()
