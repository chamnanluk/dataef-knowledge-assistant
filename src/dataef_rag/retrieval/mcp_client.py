"""Opt-in Streamable HTTP MCP client for external Khmer/English legal & finance RAG."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from typing import Any

import httpx

logger = logging.getLogger(__name__)

from dataef_rag.schemas import (
    DocumentChunk,
    DocumentMetadata,
    MCPConfig,
    RawDocument,
    RetrievedChunk,
    SourceType,
)

_KHMER_RE = re.compile(r"[\u1780-\u17FF\u19E0-\u19FF]")


def _parse_mcp_payload(response: httpx.Response) -> dict[str, Any]:
    """Parse either application/json or text/event-stream (SSE) MCP responses."""
    content_type = response.headers.get("content-type", "").lower()
    if "text/event-stream" in content_type:
        last_data: dict[str, Any] = {}
        for line in response.text.splitlines():
            if line.startswith("data:"):
                raw_json = line[5:].strip()
                if not raw_json or raw_json == "[DONE]":
                    continue
                parsed = json.loads(raw_json)
                if isinstance(parsed, dict):
                    last_data = parsed
        return last_data
    return response.json()


def _extract_tool_text_and_items(result: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    """Extract text content and optional structured items from an MCP tools/call result."""
    content_blocks = result.get("content", [])
    texts: list[str] = []
    items: list[dict[str, Any]] = []

    if isinstance(result.get("structuredContent"), dict):
        sc = result["structuredContent"]
        if isinstance(sc.get("results"), list):
            items.extend(x for x in sc["results"] if isinstance(x, dict))

    for block in content_blocks:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text" and isinstance(block.get("text"), str):
            raw_text = block["text"].strip()
            texts.append(raw_text)
            try:
                parsed = json.loads(raw_text)
                if isinstance(parsed, list):
                    items.extend(x for x in parsed if isinstance(x, dict))
                elif isinstance(parsed, dict) and isinstance(parsed.get("results"), list):
                    items.extend(x for x in parsed["results"] if isinstance(x, dict))
            except json.JSONDecodeError:
                pass

    return "\n".join(texts).strip(), items


class StreamableHTTPMCPClient:
    """Client for Streamable HTTP MCP servers (e.g. KhmerCosmos legal/finance RAG)."""

    def __init__(
        self,
        config: MCPConfig,
        *,
        token: str | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.config = config
        self._token = token if token is not None else os.environ.get(config.token_env_var, "")
        self._transport = transport
        self._session_id: str | None = None
        self._req_id = 0

    def is_configured(self) -> bool:
        """Return True when MCP has a non-empty bearer token."""
        return bool(self._token.strip())

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        return headers

    def _rpc(
        self,
        client: httpx.Client,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        is_notification: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if not is_notification:
            self._req_id += 1
            payload["id"] = self._req_id
        if params is not None:
            payload["params"] = params

        resp = client.post(self.config.server_url, headers=self._headers(), json=payload)
        resp.raise_for_status()
        if session_id := resp.headers.get("Mcp-Session-Id"):
            self._session_id = session_id

        if is_notification or not resp.text.strip():
            return {}
        data = _parse_mcp_payload(resp)
        if "error" in data:
            raise RuntimeError(f"MCP error: {data['error']}")
        return data.get("result", {})

    def _ensure_initialized(self, client: httpx.Client) -> None:
        if self._session_id is not None:
            return
        self._rpc(
            client,
            "initialize",
            {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "dataef-knowledge-assistant", "version": "0.1.0"},
            },
        )
        self._rpc(client, "notifications/initialized", is_notification=True)

    def _call_tool_with_retry(
        self,
        client: httpx.Client,
        name: str,
        arguments: dict[str, Any],
    ) -> tuple[str, list[dict[str, Any]]]:
        attempts = self.config.max_retries + 1
        for attempt in range(attempts):
            result = self._rpc(client, "tools/call", {"name": name, "arguments": arguments})
            text, items = _extract_tool_text_and_items(result)
            is_busy = "busy" in text.lower() and (result.get("isError") or not items)
            if is_busy and attempt + 1 < attempts:
                time.sleep(self.config.retry_delay_seconds)
                continue
            return text, items
        return "", []

    def search(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Query KhmerCosmos MCP via query_rag (+ get_document_page when available)."""
        if not self.is_configured():
            return []

        with httpx.Client(
            timeout=self.config.timeout_seconds,
            transport=self._transport,
        ) as client:
            self._ensure_initialized(client)
            raw_text, items = self._call_tool_with_retry(
                client,
                "query_rag",
                {"query": query, "top_k": top_k},
            )

            chunks: list[RetrievedChunk] = []
            if items:
                for idx, item in enumerate(items[:top_k], start=1):
                    doc_id = str(
                        item.get("document_id") or item.get("doc_id") or f"mcp_{idx}"
                    )
                    page_num_raw = item.get("page_number") or item.get("page")
                    page_num = int(page_num_raw) if isinstance(page_num_raw, int) else None
                    snippet = str(
                        item.get("content") or item.get("text") or item.get("snippet") or ""
                    ).strip()

                    if self.config.fetch_full_pages and page_num is not None and doc_id:
                        try:
                            full_text, _ = self._call_tool_with_retry(
                                client,
                                "get_document_page",
                                {"document_id": doc_id, "page_number": page_num},
                            )
                            if full_text and "busy" not in full_text.lower():
                                snippet = full_text
                        except (httpx.HTTPError, RuntimeError, ValueError) as exc:
                            logger.warning("get_document_page failed for %s p.%s: %s", doc_id, page_num, exc)

                    if not snippet:
                        continue

                    title = str(item.get("title") or item.get("document_title") or doc_id)
                    lang = "km" if len(_KHMER_RE.findall(snippet)) >= 3 else "en"
                    checksum = hashlib.sha256(snippet.encode("utf-8")).hexdigest()
                    chunk_id = f"mcp_{checksum[:12]}:{idx - 1}"
                    score = float(item.get("score", max(0.1, 1.0 / idx)))

                    doc_chunk = DocumentChunk(
                        chunk_id=chunk_id,
                        doc_id=doc_id,
                        content=snippet,
                        chunk_index=idx - 1,
                        start_char=0,
                        end_char=len(snippet),
                        section_heading=title,
                        metadata=DocumentMetadata(
                            source_path=f"mcp://khmercosmos/{doc_id}",
                            source_type=SourceType.TEXT,
                            language=lang,
                            title=title,
                            page_number=page_num,
                            tags=["mcp", "khmercosmos"],
                            checksum=checksum,
                        ),
                    )
                    chunks.append(
                        RetrievedChunk(
                            chunk=doc_chunk,
                            score=max(0.0, score),
                            rank=idx,
                            retriever_source="mcp",
                        )
                    )
            elif raw_text and "busy" not in raw_text.lower():
                checksum = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
                lang = "km" if len(_KHMER_RE.findall(raw_text)) >= 3 else "en"
                doc_chunk = DocumentChunk(
                    chunk_id=f"mcp_{checksum[:12]}:0",
                    doc_id=f"mcp_{checksum[:12]}",
                    content=raw_text,
                    chunk_index=0,
                    start_char=0,
                    end_char=len(raw_text),
                    section_heading="KhmerCosmos Legal & Finance",
                    metadata=DocumentMetadata(
                        source_path="mcp://khmercosmos/query_rag",
                        source_type=SourceType.TEXT,
                        language=lang,
                        title="KhmerCosmos Legal & Finance",
                        tags=["mcp", "khmercosmos"],
                        checksum=checksum,
                    ),
                )
                chunks.append(
                    RetrievedChunk(
                        chunk=doc_chunk,
                        score=0.5,
                        rank=1,
                        retriever_source="mcp",
                    )
                )
            return chunks

    def fetch_documents(self, query: str, top_k: int = 5) -> list[RawDocument]:
        """Fetch MCP search results as normalized RawDocuments for local indexing."""
        hits = self.search(query, top_k=top_k)
        docs: list[RawDocument] = []
        for item in hits:
            chunk = item.chunk
            page_num = chunk.metadata.page_number
            doc_id = (
                f"mcp_{chunk.metadata.checksum[:12]}_p{page_num}"
                if page_num is not None
                else f"mcp_{chunk.metadata.checksum[:12]}"
            )
            docs.append(
                RawDocument(
                    doc_id=doc_id,
                    content=chunk.content,
                    metadata=chunk.metadata,
                )
            )
        return docs
