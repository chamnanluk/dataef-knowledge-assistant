"""Typer CLI for DataEF Knowledge Assistant."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Annotated, Literal

import typer
import uvicorn

from dataef_rag.api.app import create_app
from dataef_rag.config import load_config
from dataef_rag.pipeline import KnowledgeAssistantPipeline
from dataef_rag.schemas import RetrievalMode, RetrievalQuery

app = typer.Typer(
    name="dataef-knowledge-assistant",
    help="Local-first bilingual (EN/KM) RAG knowledge assistant CLI.",
    no_args_is_help=True,
)


@app.command()
def ingest(
    paths: Annotated[list[Path], typer.Argument(help="Files or directories to ingest.")],
    config: Annotated[
        Path | None, typer.Option("--config", "-c", help="Path to YAML config.")
    ] = None,
) -> None:
    """Ingest and index documents into the local hybrid store."""
    cfg = load_config(config)
    pipeline = KnowledgeAssistantPipeline(cfg)
    res = pipeline.ingest([str(p) for p in paths])
    typer.echo(
        f"Scanned: {res.documents_scanned} | Indexed: {res.documents_indexed} | "
        f"Skipped: {res.documents_skipped} | Chunks written: {res.chunks_indexed}"
    )


@app.command()
def ask(
    question: Annotated[str, typer.Argument(help="Question to ask the knowledge assistant.")],
    config: Annotated[
        Path | None, typer.Option("--config", "-c", help="Path to YAML config.")
    ] = None,
    top_k: Annotated[
        int | None, typer.Option("--top-k", "-k", help="Number of chunks to retrieve.")
    ] = None,
    mode: Annotated[
        RetrievalMode | None, typer.Option("--mode", "-m", help="Retrieval mode.")
    ] = None,
    language: Annotated[
        Literal["en", "km"] | None,
        typer.Option("--language", "-l", help="Filter by language ('en' or 'km')."),
    ] = None,
    as_json: Annotated[
        bool, typer.Option("--json", help="Emit full AnswerResponse as JSON.")
    ] = False,
) -> None:
    """Ask a question and receive a grounded answer with citations."""
    cfg = load_config(config)
    pipeline = KnowledgeAssistantPipeline(cfg)
    query = RetrievalQuery(
        query=question,
        top_k=top_k or cfg.retrieval.top_k,
        mode=mode or cfg.retrieval.mode,
        min_score=cfg.retrieval.min_score,
        language_filter=language,
    )
    resp = pipeline.ask(query)
    if as_json:
        typer.echo(json.dumps(resp.model_dump(mode="json"), ensure_ascii=False, indent=2))
        return

    typer.echo(f"\nAnswer (abstained={resp.abstained}, latency={resp.latency_ms:.1f}ms):")
    typer.echo(resp.answer)
    if resp.citations:
        typer.echo("\nCitations:")
        for cit in resp.citations:
            loc = f"{cit.source_path}"
            if cit.section_heading:
                loc += f" > {cit.section_heading}"
            if cit.page_number is not None:
                loc += f" (p.{cit.page_number})"
            typer.echo(f"  - [{cit.chunk_id}] {loc}")


@app.command(name="eval")
def evaluate(
    dataset: Annotated[
        Path,
        typer.Option("--dataset", "-d", help="Path to golden Q&A YAML."),
    ] = Path("data/eval/golden_qa.yaml"),
    config: Annotated[
        Path | None, typer.Option("--config", "-c", help="Path to YAML config.")
    ] = None,
    top_k: Annotated[
        int | None, typer.Option("--top-k", "-k", help="Top-K cutoff for Hit@K / MRR.")
    ] = None,
) -> None:
    """Run offline evaluation (Hit@K, MRR, Citation Validity) on a golden Q&A dataset."""
    from dataef_rag.evaluation.evaluator import evaluate_yaml_dataset

    cfg = load_config(config)
    pipeline = KnowledgeAssistantPipeline(cfg)
    report = evaluate_yaml_dataset(pipeline, dataset, top_k=top_k or cfg.retrieval.top_k)
    typer.echo(
        f"Cases: {report.total_cases} | Top-K: {report.top_k} | "
        f"Hit@{report.top_k}: {report.hit_rate_at_k:.2%} | "
        f"MRR: {report.mrr:.3f} | Citation Validity: {report.citation_validity_rate:.2%}"
    )


@app.command()
def serve(
    host: Annotated[str, typer.Option("--host", help="Bind host.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="Bind port.")] = 8000,
    config: Annotated[
        Path | None, typer.Option("--config", "-c", help="Path to YAML config.")
    ] = None,
) -> None:
    """Start the FastAPI REST server."""
    if config is not None:
        os.environ["DATAEF_CONFIG_PATH"] = str(config)
    cfg = load_config(config)
    fastapi_app = create_app(config=cfg)
    uvicorn.run(fastapi_app, host=host, port=port)
