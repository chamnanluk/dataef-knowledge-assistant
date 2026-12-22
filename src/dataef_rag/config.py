"""YAML and environment configuration loader for dataef_rag."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

from dataef_rag.schemas import RAGConfig


def load_config(config_path: str | Path | None = None) -> RAGConfig:
    """Load RAGConfig from YAML and apply explicit environment overrides."""
    resolved_path: Path | None = None
    if config_path is not None:
        resolved_path = Path(config_path)
    elif env_path := os.environ.get("DATAEF_CONFIG_PATH"):
        resolved_path = Path(env_path)
    elif Path("configs/default.yaml").exists():
        resolved_path = Path("configs/default.yaml")

    raw_data: dict[str, Any] = {}
    if resolved_path is not None:
        if not resolved_path.exists():
            raise FileNotFoundError(f"Config file not found: {resolved_path}")
        loaded = yaml.safe_load(resolved_path.read_text(encoding="utf-8"))
        if loaded is not None:
            if not isinstance(loaded, dict):
                raise ValueError(f"Config file must contain a YAML mapping: {resolved_path}")
            raw_data = loaded

    if persist_dir := os.environ.get("DATAEF_PERSIST_DIR"):
        raw_data.setdefault("storage", {})
        raw_data["storage"]["persist_dir"] = persist_dir

    if ollama_url := os.environ.get("OLLAMA_BASE_URL"):
        raw_data.setdefault("embedding", {})
        raw_data.setdefault("generation", {})
        raw_data["embedding"]["ollama_base_url"] = ollama_url
        raw_data["generation"]["ollama_base_url"] = ollama_url

    if emb_provider := os.environ.get("DATAEF_EMBEDDING_PROVIDER"):
        raw_data.setdefault("embedding", {})
        raw_data["embedding"]["provider"] = emb_provider

    if gen_provider := os.environ.get("DATAEF_GENERATION_PROVIDER"):
        raw_data.setdefault("generation", {})
        raw_data["generation"]["provider"] = gen_provider

    if mcp_enabled := os.environ.get("DATAEF_MCP_ENABLED"):
        raw_data.setdefault("mcp", {})
        raw_data["mcp"]["enabled"] = mcp_enabled.strip().lower() in {"1", "true", "yes"}

    return RAGConfig.model_validate(raw_data)
