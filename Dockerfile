FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DATAEF_CONFIG_PATH=/app/configs/default.yaml \
    DATAEF_PERSIST_DIR=/app/.dataef_store

RUN useradd --create-home --shell /bin/bash dataef
WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml uv.lock ./
COPY src ./src
COPY configs ./configs
COPY README.md ./

RUN uv sync --frozen --no-dev --no-editable && \
    mkdir -p /app/.dataef_store && \
    chown -R dataef:dataef /app

USER dataef
EXPOSE 8000

CMD ["uv", "run", "--no-sync", "dataef-knowledge-assistant", "serve", "--host", "0.0.0.0", "--port", "8000"]
