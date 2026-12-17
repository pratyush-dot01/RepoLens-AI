"""Tests for RRF fusion, cross-encoder reranking, and hybrid retrieval."""

import math
from pathlib import Path
from typing import Sequence

import numpy as np

from app.chunker import Chunk, ChunkMetadata
from app.config import Settings
from app.embeddings import EmbeddingModel
from app.index import SearchResult, index_repository
from app.retrieve import (
    CrossEncoderReranker,
    reciprocal_rank_fusion,
    retrieve_bm25,
    retrieve_dense,
    retrieve_hybrid,
    retrieve_hybrid_rrf,
)


def _make_result(chunk_id: str, text: str, score: float = 1.0, source: str = "dense") -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        text=text,
        metadata={
            "chunk_id": chunk_id,
            "file_path": f"{chunk_id}.py",
            "start_line": 1,
            "end_line": 5,
            "symbol_name": chunk_id,
        },
        score=score,
        source=source,
    )


class _FakeTransformer:
    def encode(
        self,
        sentences: Sequence[str],
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        rows = []
        for text in sentences:
            vec = np.full(8, 0.01, dtype=np.float32)
            lower = text.lower()
            if "token" in lower or "auth" in lower:
                vec[0] += 1.0
            if "database" in lower or "sql" in lower:
                vec[1] += 1.0
            norm = float(np.linalg.norm(vec))
            rows.append(vec / norm if norm > 0 else vec)
        return np.stack(rows)


class _FakeCrossEncoder:
    def __init__(self) -> None:
        self.calls: list[list[tuple[str, str]]] = []

    def predict(
        self,
        pairs: Sequence[tuple[str, str]],
        batch_size: int = 16,
        show_progress_bar: bool = False,
    ) -> list[float]:
        self.calls.append(list(pairs))
        scores = []
        for _query, doc in pairs:
            # Prefer auth/token doc over others regardless of initial rank
            scores.append(9.5 if "validate_user_token" in doc else 1.2)
        return scores


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        repositories_dir=tmp_path / "repositories",
        max_repo_size_mb=100,
        clone_timeout_seconds=30,
        chroma_dir=tmp_path / "chroma",
        bm25_dir=tmp_path / "bm25",
        dense_top_k=5,
        bm25_top_k=5,
        rrf_k=60,
        rerank_top_n=20,
        final_top_k=5,
    )


def test_rrf_ranking_correctness_and_duplicate_merging() -> None:
    """RRF merges duplicate chunk IDs across lists and sums 1 / (k + rank) scores."""
    dense = [
        _make_result("c1", "doc 1", score=0.9, source="dense"),
        _make_result("c2", "doc 2", score=0.8, source="dense"),
        _make_result("c2", "doc 2 duplicate", score=0.7, source="dense"),
    ]
    bm25 = [
        _make_result("c2", "doc 2", score=12.0, source="bm25"),
        _make_result("c3", "doc 3", score=8.0, source="bm25"),
    ]

    fused = reciprocal_rank_fusion([dense, bm25], k=60)
    assert [r.chunk_id for r in fused] == ["c2", "c1", "c3"]
    assert math.isclose(fused[0].score, (1.0 / 62.0) + (1.0 / 61.0), rel_tol=1e-9)
    assert math.isclose(fused[1].score, 1.0 / 61.0, rel_tol=1e-9)
    assert math.isclose(fused[2].score, 1.0 / 62.0, rel_tol=1e-9)
    assert fused[0].metadata["file_path"] == "c2.py"
    assert fused[0].source == "rrf"


def test_rrf_handles_missing_and_empty_lists() -> None:
    """RRF handles empty or missing result lists gracefully."""
    bm25 = [_make_result("c1", "doc 1", score=5.0, source="bm25")]
    fused = reciprocal_rank_fusion([[], bm25], k=60)
    assert len(fused) == 1
    assert fused[0].chunk_id == "c1"
    assert reciprocal_rank_fusion([[], []], k=60) == []


def test_cross_encoder_reranker_preserves_metadata_and_handles_empty() -> None:
    """CrossEncoderReranker reorders candidates by score and handles empty inputs."""
    fake_model = _FakeCrossEncoder()
    reranker = CrossEncoderReranker(batch_size=8, model=fake_model)

    candidates = [
        _make_result("c_db", "def run_sql_query(): pass", score=0.03),
        _make_result("c_auth", "def validate_user_token(): pass", score=0.01),
    ]
    reranked = reranker.rerank("how are tokens validated?", candidates, top_k=2)

    assert [r.chunk_id for r in reranked] == ["c_auth", "c_db"]
    assert reranked[0].source == "rerank"
    assert reranked[0].metadata["start_line"] == 1
    assert reranked[0].score > reranked[1].score

    assert reranker.rerank("", candidates, top_k=2) == []
    assert reranker.rerank("query", [], top_k=2) == []
    assert reranker.rerank("query", candidates, top_k=0) == []


def test_retrieval_modes_end_to_end(tmp_path: Path) -> None:
    """Dense, BM25, hybrid RRF, and hybrid RRF+rerank all work and preserve metadata."""
    settings = _make_settings(tmp_path)
    embedder = EmbeddingModel(model=_FakeTransformer())
    reranker = CrossEncoderReranker(model=_FakeCrossEncoder())

    chunks = [
        Chunk(
            id="repo:app/auth.py:function:validate_user_token:10-12:p1",
            text="def validate_user_token(token: str) -> bool:\n    return bool(token)",
            metadata=ChunkMetadata(
                chunk_id="repo:app/auth.py:function:validate_user_token:10-12:p1",
                repository="repo",
                file_path="app/auth.py",
                language="python",
                symbol_name="validate_user_token",
                symbol_type="function",
                start_line=10,
                end_line=12,
            ),
        ),
        Chunk(
            id="repo:app/db.py:function:run_sql_query:20-22:p1",
            text="def run_sql_query(sql: str) -> list:\n    return []",
            metadata=ChunkMetadata(
                chunk_id="repo:app/db.py:function:run_sql_query:20-22:p1",
                repository="repo",
                file_path="app/db.py",
                language="python",
                symbol_name="run_sql_query",
                symbol_type="function",
                start_line=20,
                end_line=22,
            ),
        ),
    ]
    index_repository("repo", chunks, settings=settings, embedder=embedder)

    dense = retrieve_dense("repo", "auth token", top_k=2, settings=settings, embedder=embedder)
    bm25 = retrieve_bm25("repo", "validate_user_token", top_k=2, settings=settings)
    rrf = retrieve_hybrid_rrf("repo", "validate_user_token", top_k=2, settings=settings, embedder=embedder)
    hybrid = retrieve_hybrid("repo", "validate_user_token", top_k=2, settings=settings, embedder=embedder, reranker=reranker)

    assert len(dense) == 2
    assert bm25[0].metadata["file_path"] == "app/auth.py"
    assert rrf[0].metadata["file_path"] == "app/auth.py"
    assert hybrid[0].metadata["file_path"] == "app/auth.py"
    assert hybrid[0].metadata["start_line"] == 10
    assert retrieve_hybrid("repo", "   ", top_k=2, settings=settings, embedder=embedder, reranker=reranker) == []


def test_real_cross_encoder_reranking_integration() -> None:
    """Integration test verifying real cross-encoder/ms-marco-MiniLM-L-6-v2 reranking."""
    reranker = CrossEncoderReranker(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
    candidates = [
        _make_result("c_unrelated", "def add_numbers(a, b): return a + b"),
        _make_result(
            "c_relevant",
            "def parse_github_url(url: str): Validates that a GitHub HTTPS repository URL is well-formed.",
        ),
    ]
    reranked = reranker.rerank("How are GitHub repository URLs validated?", candidates, top_k=2)

    assert len(reranked) == 2
    assert reranked[0].chunk_id == "c_relevant"
    assert reranked[0].score > reranked[1].score
