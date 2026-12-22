"""Tests for offline evaluation metrics (Hit@K, MRR, Citation Validity)."""

from __future__ import annotations

from pathlib import Path

from dataef_rag.evaluation.evaluator import evaluate_yaml_dataset
from dataef_rag.pipeline import KnowledgeAssistantPipeline
from dataef_rag.schemas import RAGConfig, StorageConfig


def test_evaluation_on_sample_corpus_and_golden_qa(tmp_path: Path) -> None:
    cfg = RAGConfig(
        storage=StorageConfig(persist_dir=tmp_path / "eval_store", collection_name="eval_col")
    )
    pipeline = KnowledgeAssistantPipeline(cfg)
    sample_files = [
        Path("data/sample_docs/dataef_governance_en.md"),
        Path("data/sample_docs/dataef_policy_km.md"),
        Path("data/sample_docs/dataef_faq.yaml"),
    ]
    ingest_res = pipeline.ingest(sample_files)
    assert ingest_res.documents_indexed == 3

    report = evaluate_yaml_dataset(pipeline, "data/eval/golden_qa.yaml", top_k=5)
    assert report.total_cases == 5
    assert report.hit_rate_at_k >= 0.8
    assert report.mrr >= 0.6
    assert report.citation_validity_rate == 1.0
