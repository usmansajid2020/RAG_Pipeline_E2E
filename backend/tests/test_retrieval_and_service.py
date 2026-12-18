import pytest

from app.chunking import ParsedSegment, split_segments
from app.config import Settings
from app.evaluation import EvaluationReport, evaluate_case
from app.parsing import parse_bytes
from app.providers import DemoProvider
from app.retrieval import rank_passages, validate_citations
from app.service import RagService
from app.vector_store import InMemoryVectorStore


def test_markdown_sections_are_preserved_through_chunking():
    segments = parse_bytes(
        "guide.md",
        b"# Guide\n\nIntro text.\n\n## Retention\n\nRecords are kept for seven years.",
    )
    chunks = split_segments(segments, chunk_size=200, chunk_overlap=20)
    assert [chunk.section for chunk in chunks] == ["Guide", "Retention"]
    assert "seven years" in chunks[1].text


def test_parser_rejects_disguised_pdf_and_oversized_text():
    with pytest.raises(Exception) as disguised:
        parse_bytes("fake.pdf", b"not a pdf")
    assert disguised.value.status_code == 400
    with pytest.raises(Exception) as too_big:
        parse_bytes("notes.txt", b"x" * 1001, max_extracted_chars=1000)
    assert too_big.value.status_code == 413


def test_hybrid_ranking_prefers_exact_terms_and_deduplicates():
    candidates = [
        (
            {
                "document_id": "a",
                "filename": "a.txt",
                "chunk_index": 0,
                "text": "general employee information and office guidance",
            },
            0.91,
        ),
        (
            {
                "document_id": "b",
                "filename": "b.txt",
                "chunk_index": 0,
                "text": "personnel records retention period is seven years",
            },
            0.72,
        ),
        (
            {
                "document_id": "b",
                "filename": "b.txt",
                "chunk_index": 1,
                "text": "personnel records retention period is seven years",
            },
            0.71,
        ),
    ]
    ranked = rank_passages(
        "personnel records retention seven years",
        candidates,
        top_k=2,
        max_per_document=2,
    )
    assert ranked[0].payload["document_id"] == "b"
    assert len(ranked) == 2


def test_citation_validation_removes_invented_sources():
    cleaned, citations, grounded = validate_citations(
        "Supported [1]. Invented [9].", source_count=2
    )
    assert cleaned == "Supported [1]. Invented."
    assert citations == [1]
    assert grounded
    _, citations, grounded = validate_citations("No citation here.", source_count=2)
    assert citations == []
    assert not grounded


@pytest.mark.asyncio
async def test_demo_pipeline_deduplicates_and_abstains():
    settings = Settings(llm_provider="demo", vector_store="memory", chunk_size=300)
    service = RagService(settings, DemoProvider(settings), InMemoryVectorStore())
    segments = [ParsedSegment("Personnel records are retained for seven years after employment.")]
    first = await service.ingest_segments("policy.txt", "text/plain", segments)
    second = await service.ingest_segments("copy.txt", "text/plain", segments)
    assert not first["duplicate"]
    assert second["duplicate"]
    assert second["id"] == first["id"]

    answer = await service.ask("How long are personnel records retained?")
    assert "seven years" in answer["answer"]
    assert answer["grounded"]
    assert answer["citations"] == [1]
    assert answer["sources"][0]["filename"] == "policy.txt"

    unrelated = await service.ask("What is the orbital period of Neptune?", min_score=0.99)
    assert unrelated["retrieval"]["abstained"]
    assert unrelated["sources"] == []


def test_evaluation_metrics_include_mrr_and_abstention():
    report = EvaluationReport(
        cases=[
            evaluate_case(
                {
                    "question": "Retention?",
                    "expected_filenames": ["policy.txt"],
                    "expected_answer_phrases": ["seven years"],
                },
                {
                    "answer": "Seven years [2].",
                    "sources": [{"filename": "other.txt"}, {"filename": "policy.txt"}],
                    "citations": [2],
                    "grounded": True,
                    "retrieval": {"abstained": False},
                },
                10,
            ),
            evaluate_case(
                {
                    "question": "Unknown?",
                    "expected_filenames": [],
                    "expected_answer_phrases": ["not provide enough"],
                    "expect_abstention": True,
                },
                {
                    "answer": "The documents do not provide enough information.",
                    "sources": [],
                    "citations": [],
                    "grounded": True,
                    "retrieval": {"abstained": True},
                },
                5,
            ),
        ]
    )
    summary = report.summary()
    assert summary["expected_source_hit_rate"] == 1.0
    assert summary["mean_reciprocal_rank"] == 0.5
    assert summary["abstention_accuracy"] == 1.0
    assert summary["citation_validity_rate"] == 1.0
