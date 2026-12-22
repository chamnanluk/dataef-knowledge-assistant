# DataEF Knowledge Assistant (`dataef_rag`)

Local-first bilingual (**English / Khmer**) Retrieval-Augmented Generation (RAG) assistant built with Python 3.12, `uv`, Pydantic v2, ChromaDB, BM25 Reciprocal Rank Fusion (RRF), Typer, and FastAPI.

## Key Features

- **Local-First by Default**: Uses offline `mock` (`DeterministicHashEmbedder` + `MockGenerator`) for deterministic tests (`configs/default.yaml`), and local **Ollama** (`configs/ollama.yaml`) for 8 GB VRAM development. External providers (`gemini`) are strictly opt-in via explicit config and `GEMINI_API_KEY`.
- **Bilingual & Unicode-Safe Ingestion**: Supports `.pdf`, `.md`, `.txt`, and `.yaml`/`.yml` files with Unicode `NFC` normalization, Khmer-aware chunk boundaries, and SHA-256 checksum idempotency.
- **Hybrid Retrieval (RRF)**: Combines persistent ChromaDB dense vector search and stopword-filtered BM25 lexical search using 1-based Reciprocal Rank Fusion (`k=60`) with metadata filters (`language`, `source_type`, `tags`).
- **Grounded Generation & Abstention**: Enforces `[chunk_id]` citations, strips hallucinated citation IDs, locks response language (`en`/`km`), and abstains when evidence is insufficient.
- **Web UI, REST API, CLI & Eval**: Includes a modern chat-style Web UI (`GET /`) with one-click file upload (`POST /v1/upload`), FastAPI endpoints (`/health`, `/v1/ingest`, `/v1/query`, `/docs`), a Typer CLI (`ingest`, `ask`, `eval`, `serve`), and offline Hit@K / MRR / Citation Validity evaluation.

---

## 1. Prerequisites

- **Python `>= 3.12`** and **`uv`** (`pip install uv` or [astral.sh/uv](https://docs.astral.sh/uv/))
- *(Optional)* **Docker** (for containerized serving)
- *(Optional)* **Ollama** (for local LLM & multilingual embeddings)

---

## 2. Local Installation & Verification

```bash
git clone <your-repo-url> dataef-knowledge-assistant
cd dataef-knowledge-assistant

# Install dependencies into .venv
uv sync

# Verify package imports, offline test suite, and linter
uv run python -c "import dataef_rag, dataef_knowledge_assistant; print('OK')"
uv run pytest -q
uv run ruff check src tests
```

---

## 3. Running Locally (`uv run`)

### Option A: Offline Mode (`configs/default.yaml` — no LLM/API required)

```bash
# 1. Ingest documents
uv run dataef-knowledge-assistant ingest data/sample_docs --config configs/default.yaml

# 2. Ask a question from CLI
uv run dataef-knowledge-assistant ask "What local Ollama models are recommended?" --config configs/default.yaml

# 3. Run offline evaluation
uv run dataef-knowledge-assistant eval --dataset data/eval/golden_qa.yaml --config configs/default.yaml

# 4. Start Web UI & FastAPI server
uv run dataef-knowledge-assistant serve --host 127.0.0.1 --port 8000 --config configs/default.yaml
```

Open **`http://127.0.0.1:8000/`** (Web UI) or **`http://127.0.0.1:8000/docs`** (Swagger API).

### Option B: Local Ollama Mode (`configs/ollama.yaml` — 8 GB VRAM)

1. **Pull Ollama models**:
   - Multilingual embeddings (English + Khmer):
     ```bash
     ollama pull bge-m3
     ```
   - Chat model:
     - For **English**: `ollama pull qwen2.5:7b-instruct` (configured in `configs/ollama.yaml`)
     - For **Khmer + English**: `ollama pull gemma3:4b` (update `generation.model_name: gemma3:4b` in `configs/ollama.yaml`)

   > **Windows + WSL2 Note**: If Ollama runs on Windows while the app runs in WSL2/Docker, set `OLLAMA_HOST=0.0.0.0` in Windows Environment Variables and restart Ollama so WSL2/Docker can reach port `11434`.

2. **Ingest & Serve in WSL2**:
   ```bash
   # If Ollama runs on Windows, point OLLAMA_BASE_URL to the Windows host IP:
   export OLLAMA_BASE_URL="http://$(ip route | awk '/default/ {print $3}'):11434"

   uv run dataef-knowledge-assistant ingest data/sample_docs --config configs/ollama.yaml
   uv run dataef-knowledge-assistant serve --host 127.0.0.1 --port 8000 --config configs/ollama.yaml
   ```

---

## 4. Running with Docker (Non-Root, Local-First)

1. **Build the image**:
   ```bash
   docker build -t dataef-knowledge-assistant .
   ```

2. **Create the local store directory** (so it is owned by your user, UID `1000`, matching the container's `dataef` user):
   ```bash
   mkdir -p .dataef_store_bgem3 data/pdfs
   ```

3. **Run the container** (connected to Ollama on your host):
   ```bash
   docker run -d --rm --name dataef-api -p 8000:8000 \
     --add-host=host.docker.internal:host-gateway \
     -e DATAEF_CONFIG_PATH=/app/configs/ollama.yaml \
     -e OLLAMA_BASE_URL=http://host.docker.internal:11434 \
     -e DATAEF_PERSIST_DIR=/app/.dataef_store_bgem3 \
     -v "$(pwd)/configs:/app/configs" \
     -v "$(pwd)/data:/app/data" \
     -v "$(pwd)/.dataef_store_bgem3:/app/.dataef_store_bgem3" \
     dataef-knowledge-assistant
   ```

4. **Use the Web UI**:
   - Open **`http://localhost:8000/`**.
   - Under **1. Knowledge Ingestion**, click **Choose Files** (`.pdf`, `.md`, `.txt`, `.yaml`) and click **Upload & Ingest Document**.
   - Under **2. Ask a Question**, type your question and click **Ask**.

   *(View logs with `docker logs -f dataef-api` or stop with `docker stop dataef-api`.)*

---

## 5. Configuration & Environment Overrides

Pipeline settings in [`configs/default.yaml`](configs/default.yaml) and [`configs/ollama.yaml`](configs/ollama.yaml) are validated against `RAGConfig` in [`src/dataef_rag/schemas.py`](src/dataef_rag/schemas.py). See [`.env.example`](.env.example):

- `DATAEF_CONFIG_PATH`: Path to YAML config (`configs/default.yaml` or `configs/ollama.yaml`)
- `DATAEF_PERSIST_DIR`: Override storage directory (use separate directories when switching embedding dimensions, e.g., `384` vs `768` vs `1024`)
- `OLLAMA_BASE_URL`: Ollama server URL (default `http://localhost:11434`)
- `GEMINI_API_KEY`: Opt-in only when `provider: gemini` is explicitly configured (install extra with `uv sync --extra gemini`)
