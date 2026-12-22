---
title: DataEF Local-First Governance & Architecture Guide
language: en
tags:
  - governance
  - architecture
  - security
---
# DataEF Local-First Governance

DataEF Knowledge Assistant operates local-first by default so internal policy documents and synthetic datasets never leave the local workstation without explicit configuration.

## Hardware & Model Baseline
Local development targets an 8 GB VRAM workstation using quantized Ollama models such as `qwen2.5:7b-instruct` for chat generation and `nomic-embed-text` for dense embeddings.

## Ingestion & Integrity Rules
Every document is normalized to Unicode NFC before chunking, and tracked using a deterministic SHA-256 checksum. Re-ingesting an unchanged document skips duplicate indexing, while modified documents replace stale chunks atomically.

## Grounded Citations & Abstention
All generated answers must cite supporting `chunk_id` values from retrieved evidence. When retrieved evidence is empty or below the minimum evidence threshold, the assistant must abstain rather than speculate.
