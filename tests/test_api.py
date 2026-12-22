"""FastAPI endpoint tests using TestClient."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from dataef_rag.api.app import create_app
from dataef_rag.pipeline import KnowledgeAssistantPipeline
from dataef_rag.schemas import RAGConfig, StorageConfig


def test_api_health_ingest_and_query(tmp_path: Path) -> None:
    doc = tmp_path / "mef_guide.md"
    doc.write_text(
        "# Governance\nDataEF keeps all embeddings and chat models local-first by default.",
        encoding="utf-8",
    )

    cfg = RAGConfig(storage=StorageConfig(persist_dir=tmp_path / "store", collection_name="api_test"))
    pipeline = KnowledgeAssistantPipeline(cfg)
    client = TestClient(create_app(config=cfg, pipeline=pipeline))

    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert "DataEF Knowledge Assistant" in root_resp.text

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "ok"
    assert health_resp.json()["embedding_provider"] == "mock"

    ingest_resp = client.post("/v1/ingest", json={"paths": [str(doc)]})
    assert ingest_resp.status_code == 200
    assert ingest_resp.json()["documents_indexed"] == 1

    query_resp = client.post(
        "/v1/query",
        json={"query": "local-first embeddings", "top_k": 3},
    )
    assert query_resp.status_code == 200
    body = query_resp.json()
    assert body["abstained"] is False
    assert len(body["citations"]) >= 1

    missing_resp = client.post("/v1/ingest", json={"paths": [str(tmp_path / "missing.md")]})
    assert missing_resp.status_code == 404

    blank_query_resp = client.post("/v1/query", json={"query": "   "})
    assert blank_query_resp.status_code == 422


def test_api_upload_and_ingest_file(tmp_path: Path) -> None:
    cfg = RAGConfig(
        storage=StorageConfig(persist_dir=tmp_path / "upload_store", collection_name="upload_test")
    )
    pipeline = KnowledgeAssistantPipeline(cfg)
    client = TestClient(create_app(config=cfg, pipeline=pipeline))

    upload_resp = client.post(
        "/v1/upload",
        files=[("files", ("policy_note.md", b"# Retention\nLogs are kept for 90 days.", "text/markdown"))],
    )
    assert upload_resp.status_code == 200
    assert upload_resp.json()["documents_indexed"] == 1
    assert upload_resp.json()["chunks_indexed"] >= 1

    query_resp = client.post("/v1/query", json={"query": "How long are logs kept?"})
    assert query_resp.status_code == 200
    assert query_resp.json()["abstained"] is False

    bad_resp = client.post(
        "/v1/upload",
        files=[("files", ("malware.exe", b"binary", "application/octet-stream"))],
    )
    assert bad_resp.status_code == 400

    # MCP ingest returns 400 when no token is configured
    mcp_no_token = client.post("/v1/ingest/mcp", json={"query": "tax law", "top_k": 2})
    assert mcp_no_token.status_code == 400
