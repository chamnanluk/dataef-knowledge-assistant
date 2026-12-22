"""Offline evaluation harness computing Hit@K, MRR, and Citation Validity Rate."""

from __future__ import annotations

from pathlib import Path

import yaml

from dataef_rag.pipeline import KnowledgeAssistantPipeline
from dataef_rag.schemas import EvalCase, EvalCaseResult, EvalReport, RetrievalQuery


def _source_matches(actual_path: str, expected_sources: list[str]) -> bool:
    normalized_actual = actual_path.replace("\\", "/")
    return any(
        normalized_actual == exp.replace("\\", "/")
        or normalized_actual.endswith(exp.replace("\\", "/"))
        for exp in expected_sources
    )


def evaluate_cases(
    pipeline: KnowledgeAssistantPipeline,
    cases: list[EvalCase],
    *,
    top_k: int = 5,
) -> EvalReport:
    """Evaluate retrieval and citation grounding across a list of EvalCase items."""
    if not cases:
        return EvalReport(
            total_cases=0,
            top_k=top_k,
            hit_rate_at_k=0.0,
            mrr=0.0,
            citation_validity_rate=0.0,
            results=[],
        )

    results: list[EvalCaseResult] = []
    hits = 0
    rr_sum = 0.0
    valid_citations_count = 0

    for case in cases:
        resp = pipeline.ask(
            RetrievalQuery(
                query=case.question,
                top_k=top_k,
                mode=pipeline.config.retrieval.mode,
                min_score=pipeline.config.retrieval.min_score,
            )
        )
        retrieved_ids = {item.chunk.chunk_id for item in resp.retrieved_chunks}

        reciprocal_rank = 0.0
        hit = False
        for item in resp.retrieved_chunks:
            if _source_matches(item.chunk.metadata.source_path, case.expected_sources):
                hit = True
                reciprocal_rank = 1.0 / item.rank
                break

        citation_valid = (
            not resp.abstained
            and len(resp.citations) > 0
            and all(c.chunk_id in retrieved_ids for c in resp.citations)
        )

        if hit:
            hits += 1
        rr_sum += reciprocal_rank
        if citation_valid:
            valid_citations_count += 1

        results.append(
            EvalCaseResult(
                question=case.question,
                hit_at_k=hit,
                reciprocal_rank=round(reciprocal_rank, 4),
                citation_valid=citation_valid,
                abstained=resp.abstained,
            )
        )

    total = len(cases)
    return EvalReport(
        total_cases=total,
        top_k=top_k,
        hit_rate_at_k=round(hits / total, 4),
        mrr=round(rr_sum / total, 4),
        citation_validity_rate=round(valid_citations_count / total, 4),
        results=results,
    )


def evaluate_yaml_dataset(
    pipeline: KnowledgeAssistantPipeline,
    dataset_path: str | Path,
    *,
    top_k: int = 5,
) -> EvalReport:
    """Load golden Q&A cases from YAML and run evaluation."""
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {path}")

    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    items = raw.get("cases", []) if isinstance(raw, dict) else raw
    if not isinstance(items, list):
        raise TypeError(f"Evaluation dataset must be a list or mapping with 'cases': {path}")

    cases = [EvalCase.model_validate(item) for item in items]
    return evaluate_cases(pipeline, cases, top_k=top_k)
