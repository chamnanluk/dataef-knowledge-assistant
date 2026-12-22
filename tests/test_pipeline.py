"""End-to-end tests for grounded generation, citation filtering, abstention, and pipeline."""

from __future__ import annotations

from pathlib import Path

from dataef_rag.generation.generator import OllamaGenerator, filter_valid_citations
from dataef_rag.pipeline import KnowledgeAssistantPipeline
from dataef_rag.schemas import RAGConfig, RetrievalQuery, RetrievedChunk, StorageConfig


class _HallucinatingGenerator:
    """Test double that emits one real citation and one hallucinated citation."""

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> tuple[str, list[str], bool]:
        real_id = chunks[0].chunk.chunk_id
        return (
            f"Answer using [{real_id}] and [fake999:99].",
            [real_id, "fake999:99"],
            False,
        )


def test_filter_valid_citations_strips_hallucinations(tmp_path: Path) -> None:
    doc_file = tmp_path / "policy.md"
    doc_file.write_text("# Access\nUse SSH keys for deployment.", encoding="utf-8")

    cfg = RAGConfig(storage=StorageConfig(persist_dir=tmp_path / "store", collection_name="p4_cit"))
    pipeline = KnowledgeAssistantPipeline(cfg)
    ingest_res = pipeline.ingest([doc_file])
    assert ingest_res.documents_indexed == 1

    retrieved = pipeline.retriever.retrieve(RetrievalQuery(query="SSH keys deployment"))
    citations = filter_valid_citations(
        ["nonexistent:0", retrieved[0].chunk.chunk_id],
        retrieved,
    )
    assert len(citations) == 1
    assert citations[0].chunk_id == retrieved[0].chunk.chunk_id


def test_pipeline_ingest_ask_and_abstention(tmp_path: Path) -> None:
    doc_file = tmp_path / "guide.md"
    doc_file.write_text(
        "# Backup Policy\nDaily automated backups run at 02:00 UTC and are encrypted at rest.",
        encoding="utf-8",
    )

    cfg = RAGConfig(storage=StorageConfig(persist_dir=tmp_path / "store", collection_name="p4_e2e"))
    pipeline = KnowledgeAssistantPipeline(cfg)

    res1 = pipeline.ingest([doc_file])
    assert res1.documents_scanned == 1
    assert res1.documents_indexed == 1
    assert res1.chunks_indexed >= 1

    # Second ingest should skip unchanged file
    res2 = pipeline.ingest([doc_file])
    assert res2.documents_skipped == 1
    assert res2.documents_indexed == 0

    # Grounded answer
    ans = pipeline.ask("When do automated backups run?")
    assert ans.abstained is False
    assert len(ans.citations) >= 1
    assert ans.citations[0].source_path.endswith("guide.md")

    # Unrelated question triggers abstention
    abstain_ans = pipeline.ask("What is the orbital velocity of Mars?")
    assert abstain_ans.abstained is True
    assert abstain_ans.citations == []


def test_pipeline_strips_hallucinated_citations_from_generator(tmp_path: Path) -> None:
    doc_file = tmp_path / "ops.md"
    doc_file.write_text("# Operations\nRotate API tokens every 90 days.", encoding="utf-8")

    cfg = RAGConfig(storage=StorageConfig(persist_dir=tmp_path / "store", collection_name="p4_hal"))
    pipeline = KnowledgeAssistantPipeline(cfg, generator=_HallucinatingGenerator())
    pipeline.ingest([doc_file])

    ans = pipeline.ask("How often should API tokens be rotated?")
    assert ans.abstained is False
    assert len(ans.citations) == 1
    assert all(c.chunk_id != "fake999:99" for c in ans.citations)


def test_ollama_generator_routes_khmer_and_english_models() -> None:
    gen = OllamaGenerator(
        model_name="qwen2.5:7b-instruct",
        khmer_model_name="gemma3:4b",
    )
    assert gen.select_model("What is Data Owner?") == "qwen2.5:7b-instruct"
    assert gen.select_model("តើប្រធានទិន្នន័យជាអ្នកណា?") == "gemma3:4b"
