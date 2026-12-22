"""Offline unit tests for StreamableHTTPMCPClient and pipeline integration."""

from __future__ import annotations

import json
from pathlib import Path

import httpx

from dataef_rag.pipeline import KnowledgeAssistantPipeline
from dataef_rag.retrieval.mcp_client import StreamableHTTPMCPClient
from dataef_rag.schemas import MCPConfig, RAGConfig, RetrievalQuery, StorageConfig


def test_mcp_client_initialize_retry_and_full_page() -> None:
    calls: list[str] = []
    rag_attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal rag_attempts
        assert request.headers.get("Authorization") == "Bearer test_token"
        body = json.loads(request.content.decode("utf-8"))
        method = body["method"]
        calls.append(method)

        if method == "initialize":
            return httpx.Response(
                200,
                headers={"Mcp-Session-Id": "sess-123"},
                json={"jsonrpc": "2.0", "id": body["id"], "result": {"capabilities": {}}},
            )
        if method == "notifications/initialized":
            return httpx.Response(202, text="")
        if method == "tools/call":
            tool_name = body["params"]["name"]
            if tool_name == "query_rag":
                rag_attempts += 1
                if rag_attempts == 1:
                    return httpx.Response(
                        200,
                        json={
                            "jsonrpc": "2.0",
                            "id": body["id"],
                            "result": {
                                "isError": True,
                                "content": [{"type": "text", "text": "Search service is busy"}],
                            },
                        },
                    )
                payload = {
                    "results": [
                        {
                            "document_id": "law_2024_01",
                            "title": "Law on Financial Management",
                            "page_number": 5,
                            "score": 0.91,
                            "snippet": "Short snippet",
                        }
                    ]
                }
                return httpx.Response(
                    200,
                    headers={"Content-Type": "text/event-stream"},
                    text=f"data: {json.dumps({'jsonrpc': '2.0', 'id': body['id'], 'result': {'content': [{'type': 'text', 'text': json.dumps(payload)}]}})}\n\n",
                )
            if tool_name == "get_document_page":
                return httpx.Response(
                    200,
                    json={
                        "jsonrpc": "2.0",
                        "id": body["id"],
                        "result": {
                            "content": [
                                {
                                    "type": "text",
                                    "text": "Full page text: Ministry of Economy and Finance regulates public finance.",
                                }
                            ]
                        },
                    },
                )
        return httpx.Response(404)

    client = StreamableHTTPMCPClient(
        MCPConfig(enabled=True, retry_delay_seconds=0.01, max_retries=2),
        token="test_token",
        transport=httpx.MockTransport(handler),
    )
    results = client.search("public finance regulation", top_k=3)
    assert len(results) == 1
    assert results[0].retriever_source == "mcp"
    assert results[0].chunk.metadata.page_number == 5
    assert "Ministry of Economy and Finance" in results[0].chunk.content
    assert rag_attempts == 2


def test_pipeline_merges_mcp_results_when_enabled(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body["method"] == "initialize":
            return httpx.Response(200, headers={"Mcp-Session-Id": "s1"}, json={"jsonrpc": "2.0", "id": 1, "result": {}})
        if body["method"] == "notifications/initialized":
            return httpx.Response(202, text="")
        payload = {
            "results": [
                {
                    "document_id": "khmer_tax_01",
                    "title": "Tax Law",
                    "page_number": 2,
                    "content": "Taxpayers must submit annual tax declarations before March 31.",
                }
            ]
        }
        return httpx.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": body["id"],
                "result": {"content": [{"type": "text", "text": json.dumps(payload)}]},
            },
        )

    cfg = RAGConfig(
        storage=StorageConfig(persist_dir=tmp_path / "mcp_store", collection_name="mcp_col"),
        mcp=MCPConfig(enabled=True, fetch_full_pages=False),
    )
    mcp_client = StreamableHTTPMCPClient(
        cfg.mcp,
        token="tok",
        transport=httpx.MockTransport(handler),
    )
    pipeline = KnowledgeAssistantPipeline(cfg, mcp_client=mcp_client)

    ans = pipeline.ask(RetrievalQuery(query="When must annual tax declarations be submitted?"))
    assert ans.abstained is False
    assert len(ans.citations) == 1
    assert ans.citations[0].source_path == "mcp://khmercosmos/khmer_tax_01"


def test_pipeline_ingest_mcp_caches_locally_with_idempotency(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body["method"] == "initialize":
            return httpx.Response(200, headers={"Mcp-Session-Id": "s2"}, json={"jsonrpc": "2.0", "id": 1, "result": {}})
        if body["method"] == "notifications/initialized":
            return httpx.Response(202, text="")
        payload = {
            "results": [
                {
                    "document_id": "subdecree_2025",
                    "title": "Sub-Decree on Digital Economy",
                    "page_number": 3,
                    "content": "The Digital Economy Committee oversees inter-ministerial data sharing.",
                }
            ]
        }
        return httpx.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": body["id"],
                "result": {"content": [{"type": "text", "text": json.dumps(payload)}]},
            },
        )

    cfg = RAGConfig(
        storage=StorageConfig(persist_dir=tmp_path / "mcp_ingest_store", collection_name="mcp_ing_col"),
        mcp=MCPConfig(enabled=False, fetch_full_pages=False),
    )
    mcp_client = StreamableHTTPMCPClient(cfg.mcp, token="tok", transport=httpx.MockTransport(handler))
    pipeline = KnowledgeAssistantPipeline(cfg, mcp_client=mcp_client)

    res1 = pipeline.ingest_mcp("digital economy data sharing", top_k=3)
    assert res1.documents_indexed == 1
    assert res1.chunks_indexed >= 1

    # Re-ingesting the same MCP content skips via SHA-256 checksum
    res2 = pipeline.ingest_mcp("digital economy data sharing", top_k=3)
    assert res2.documents_skipped == 1
    assert res2.documents_indexed == 0

    # Local ask works without calling MCP live
    ans = pipeline.ask(RetrievalQuery(query="Who oversees inter-ministerial data sharing?", include_mcp=False))
    assert ans.abstained is False
    assert ans.citations[0].source_path == "mcp://khmercosmos/subdecree_2025"
