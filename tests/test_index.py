"""Tests for ChromaDB dense indexing and BM25 keyword indexing."""

from pathlib import Path
from typing import Sequence

import numpy as np

from app.chunker import Chunk, ChunkMetadata
from app.config import Settings
from app.embeddings import EmbeddingModel
from app.index import (
    _bm25_index_path,
    index_repository,
    search_bm25,
    search_dense,
    tokenize_code_and_text,
)


class _KeywordAwareFakeTransformer:
    """Fake SentenceTransformer mapping domain keywords to distinct orthogonal axes."""

    _AXES = {
        "token": 0,
        "auth": 0,
        "validate": 0,
        "database": 1,
        "sql": 1,
        "query": 1,
        "markdown": 2,
        "readme": 2,
        "install": 2,
    }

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
            for kw, axis in self._AXES.items():
                if kw in lower:
                    vec[axis] += 1.0
            norm = float(np.linalg.norm(vec))
            if norm > 0:
                vec = vec / norm
            rows.append(vec)
        return np.stack(rows)


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        repositories_dir=tmp_path / "repositories",
        max_repo_size_mb=100,
        clone_timeout_seconds=30,
        chroma_dir=tmp_path / "chroma",
        bm25_dir=tmp_path / "bm25",
        dense_top_k=3,
        bm25_top_k=3,
    )


def _sample_chunks(repo: str = "octocat/demo") -> list[Chunk]:
    items = [
        (
            "app/auth.py",
            "python",
            "validate_user_token",
            "function",
            10,
            15,
            "def validate_user_token(token: str) -> bool:\n    return token.startswith('tok_')",
        ),
        (
            "app/db.py",
            "python",
            "run_sql_query",
            "function",
            20,
            26,
            "def run_sql_query(sql: str) -> list:\n    return execute_database(sql)",
        ),
        (
            "README.md",
            "markdown",
            "Installation",
            "section",
            1,
            5,
            "# Installation\nRun pip install -r requirements.txt",
        ),
    ]
    chunks: list[Chunk] = []
    for fpath, lang, sym, stype, start, end, text in items:
        cid = f"{repo}:{fpath}:{stype}:{sym}:{start}-{end}:p1"
        meta = ChunkMetadata(
            chunk_id=cid,
            repository=repo,
            file_path=fpath,
            language=lang,
            symbol_name=sym,
            symbol_type=stype,
            start_line=start,
            end_line=end,
        )
        chunks.append(Chunk(id=cid, text=text, metadata=meta))
    return chunks


def test_tokenizer_splits_snake_and_camel_case() -> None:
    """Identifier tokenizer splits snake_case and camelCase while keeping full identifier."""
    snake_tokens = tokenize_code_and_text("validate_user_token")
    camel_tokens = tokenize_code_and_text("validateUserToken")

    assert "validate_user_token" in snake_tokens
    assert {"validate", "user", "token"}.issubset(snake_tokens)
    assert "validateusertoken" in camel_tokens
    assert {"validate", "user", "token"}.issubset(camel_tokens)


def test_dense_and_bm25_retrieval_preserve_metadata(tmp_path: Path) -> None:
    """Dense and BM25 searches return ranked results with file paths and line numbers intact."""
    settings = _make_settings(tmp_path)
    embedder = EmbeddingModel(model=_KeywordAwareFakeTransformer())
    chunks = _sample_chunks("octocat/demo")

    stats = index_repository("octocat/demo", chunks, settings=settings, embedder=embedder)
    assert stats.total_chunks == 3
    assert stats.embedded_chunks == 3
    assert stats.skipped_unchanged == 0

    dense_hits = search_dense("octocat/demo", "how are auth tokens validated?", settings=settings, embedder=embedder)
    assert len(dense_hits) >= 1
    assert dense_hits[0].metadata["file_path"] == "app/auth.py"
    assert dense_hits[0].metadata["start_line"] == 10
    assert dense_hits[0].metadata["end_line"] == 15
    assert dense_hits[0].source == "dense"

    bm25_hits = search_bm25("octocat/demo", "validate_user_token", settings=settings)
    assert len(bm25_hits) >= 1
    assert bm25_hits[0].metadata["symbol_name"] == "validate_user_token"
    assert bm25_hits[0].metadata["file_path"] == "app/auth.py"
    assert bm25_hits[0].metadata["start_line"] == 10
    assert bm25_hits[0].source == "bm25"


def test_repository_collection_isolation(tmp_path: Path) -> None:
    """Different repositories use isolated ChromaDB collections and BM25 indexes."""
    settings = _make_settings(tmp_path)
    embedder = EmbeddingModel(model=_KeywordAwareFakeTransformer())

    index_repository("org/repo-a", _sample_chunks("org/repo-a")[:1], settings=settings, embedder=embedder)
    index_repository("org/repo-b", _sample_chunks("org/repo-b")[1:2], settings=settings, embedder=embedder)

    a_hits = search_bm25("org/repo-a", "run_sql_query", settings=settings)
    b_hits = search_bm25("org/repo-b", "run_sql_query", settings=settings)
    assert a_hits == []
    assert len(b_hits) == 1
    assert b_hits[0].metadata["repository"] == "org/repo-b"

    a_dense = search_dense("org/repo-a", "database sql", settings=settings, embedder=embedder)
    assert all(hit.metadata["repository"] == "org/repo-a" for hit in a_dense)


def test_incremental_indexing_skips_unchanged_and_prevents_duplicates(tmp_path: Path) -> None:
    """Re-indexing unchanged chunks skips re-embedding and avoids duplicate records."""
    settings = _make_settings(tmp_path)
    embedder = EmbeddingModel(model=_KeywordAwareFakeTransformer())
    chunks = _sample_chunks("octocat/demo")

    first = index_repository("octocat/demo", chunks, settings=settings, embedder=embedder)
    assert first.embedded_chunks == 3

    second = index_repository("octocat/demo", chunks, settings=settings, embedder=embedder)
    assert second.embedded_chunks == 0
    assert second.skipped_unchanged == 3

    hits = search_dense("octocat/demo", "token", top_k=10, settings=settings, embedder=embedder)
    assert len(hits) == 3


def test_empty_queries_empty_indexes_and_corrupted_bm25(tmp_path: Path) -> None:
    """Empty queries, missing/empty indexes, and corrupted BM25 files are handled safely."""
    settings = _make_settings(tmp_path)
    embedder = EmbeddingModel(model=_KeywordAwareFakeTransformer())

    assert search_dense("missing/repo", "hello", settings=settings, embedder=embedder) == []
    assert search_bm25("missing/repo", "hello", settings=settings) == []

    index_repository("empty/repo", [], settings=settings, embedder=embedder)
    assert search_dense("empty/repo", "", settings=settings, embedder=embedder) == []
    assert search_dense("empty/repo", "hello", settings=settings, embedder=embedder) == []
    assert search_bm25("empty/repo", "", settings=settings) == []
    assert search_bm25("empty/repo", "hello", settings=settings) == []

    bm25_file = _bm25_index_path(settings.bm25_dir, "empty/repo")
    bm25_file.write_text("{corrupted json", encoding="utf-8")
    assert search_bm25("empty/repo", "hello", settings=settings) == []
