"""Tests for retrieval evaluation dataset, metrics, and abstention evaluation."""

import math
from unittest.mock import patch

from app.agent import AgentResponse
from app.index import SearchResult
from eval.run_eval import (
    compute_chunk_hit_at_k,
    compute_hit_at_k,
    compute_mrr_at_k,
    compute_recall_at_k,
    evaluate_unanswerable_abstention,
    is_chunk_hit_at_k,
    is_hit_at_k,
    load_questions,
)


def _hit(chunk_id: str, file_path: str | None = None) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        text="code",
        metadata={"file_path": file_path or chunk_id},
        score=1.0,
        source="rrf",
    )


def test_hit_at_k_metric_calculation() -> None:
    """is_hit_at_k and compute_hit_at_k compute exact file-level Hit@k scores."""
    results = [_hit("a.py"), _hit("b.py"), _hit("c.py"), _hit("d.py"), _hit("e.py"), _hit("f.py")]

    assert is_hit_at_k(results, "c.py", k=5) is True
    assert is_hit_at_k(results, "f.py", k=5) is False
    assert is_hit_at_k(results, "f.py", k=6) is True
    assert is_hit_at_k([], "a.py", k=5) is False

    score = compute_hit_at_k(
        [
            (results, "b.py"),
            (results, "f.py"),
        ],
        k=5,
    )
    assert score == 0.5
    assert compute_hit_at_k([], k=5) == 0.0


def test_chunk_hit_recall_and_mrr_metrics() -> None:
    """Chunk-level Hit@k, Recall@k, and MRR@k handle multi-chunk gold labels accurately."""
    r1 = [_hit("c1"), _hit("c2"), _hit("c3"), _hit("c4"), _hit("c5"), _hit("c6")]
    r2 = [_hit("x1"), _hit("c9"), _hit("x3"), _hit("x4"), _hit("x5")]

    assert is_chunk_hit_at_k(r1, ["c2", "c6"], k=5) is True
    assert is_chunk_hit_at_k(r1, ["c6"], k=5) is False

    evaluations = [
        (r1, ["c2", "c6"]),  # 1/2 recalled, first hit at rank 2 -> RR = 0.5
        (r2, ["c9"]),        # 1/1 recalled, first hit at rank 2 -> RR = 0.5
    ]
    assert compute_chunk_hit_at_k(evaluations, k=5) == 1.0
    assert math.isclose(compute_recall_at_k(evaluations, k=5), 0.75, rel_tol=1e-9)
    assert math.isclose(compute_mrr_at_k(evaluations, k=5), 0.5, rel_tol=1e-9)


def test_questions_dataset_structure() -> None:
    """Evaluation dataset contains 60 verified questions: 30 dev, 20 held-out, 10 unanswerable."""
    questions = load_questions()
    assert len(questions) == 60

    dev = [q for q in questions if q["split"] == "dev" and q["answerable"]]
    held_out = [q for q in questions if q["split"] == "held_out" and q["answerable"]]
    unanswerable = [q for q in questions if not q["answerable"]]

    assert len(dev) == 30
    assert len(held_out) == 20
    assert len(unanswerable) == 10
    assert all(q.get("verified") is True for q in questions)
    assert all(len(q.get("expected_chunk_ids", [])) >= 1 for q in dev + held_out)

    repos = {q["repository"] for q in questions}
    assert repos == {"repo-lens-ai", "pallets/flask"}

    categories = {q.get("category") for q in dev + held_out}
    assert {
        "function_lookup",
        "class_understanding",
        "cross_file_flow",
        "implementation_detail",
        "architecture",
    }.issubset(categories)


def test_unanswerable_abstention_evaluator_mocked() -> None:
    """evaluate_unanswerable_abstention computes exact abstention accuracy across unanswerable items."""
    questions = load_questions()

    def fake_run_agent(repository_name: str, question: str, **kwargs) -> AgentResponse:
        return AgentResponse(
            question=question,
            repository_name=repository_name,
            final_answer="ABSTAIN: Insufficient evidence in repository.",
            abstained=True,
            step_count=2,
            tool_call_count=1,
            tool_results=[],
            citations=[],
            rejected_citations=[],
            citation_status="no_citations",
        )

    with patch("eval.run_eval.run_agent", side_effect=fake_run_agent):
        res = evaluate_unanswerable_abstention(questions, llm=object())

    assert res["status"] == "completed"
    assert res["n"] == 10
    assert res["abstained_count"] == 10
    assert res["abstention_accuracy"] == 1.0
