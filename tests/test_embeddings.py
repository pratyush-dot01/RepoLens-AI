"""Tests for local Sentence Transformers embedding generation."""

import math
from typing import Sequence

import numpy as np

from app.embeddings import BGE_QUERY_INSTRUCTION, EmbeddingModel


class _FakeSentenceTransformer:
    """Deterministic fake SentenceTransformer for fast unit tests."""

    def __init__(self, dim: int = 8) -> None:
        self.dim = dim
        self.calls: list[tuple[list[str], int, bool]] = []

    def encode(
        self,
        sentences: Sequence[str],
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        self.calls.append((list(sentences), batch_size, normalize_embeddings))
        rows = []
        for text in sentences:
            vec = np.zeros(self.dim, dtype=np.float32)
            for idx, ch in enumerate(text.encode("utf-8")):
                vec[idx % self.dim] += float(ch)
            if normalize_embeddings:
                norm = float(np.linalg.norm(vec))
                if norm > 0:
                    vec = vec / norm
            rows.append(vec)
        return np.stack(rows)


def test_embed_documents_and_query_unit_normalized() -> None:
    """Documents and queries produce normalized vectors and apply BGE query instruction."""
    fake = _FakeSentenceTransformer(dim=8)
    model = EmbeddingModel(model_name="BAAI/bge-small-en-v1.5", batch_size=2, model=fake)

    doc_vecs = model.embed_documents(["def foo(): pass", "class Bar: pass"])
    assert len(doc_vecs) == 2
    assert len(doc_vecs[0]) == 8
    for vec in doc_vecs:
        norm = math.sqrt(sum(v * v for v in vec))
        assert math.isclose(norm, 1.0, rel_tol=1e-5)

    query_vec = model.embed_query("how does foo work?")
    assert len(query_vec) == 8
    assert math.isclose(math.sqrt(sum(v * v for v in query_vec)), 1.0, rel_tol=1e-5)

    # Verify query instruction was prepended only for query, not documents
    assert fake.calls[0][0] == ["def foo(): pass", "class Bar: pass"]
    assert fake.calls[0][1] == 2
    assert fake.calls[1][0] == [f"{BGE_QUERY_INSTRUCTION}how does foo work?"]


def test_embed_empty_inputs_handled_gracefully() -> None:
    """Empty document list or blank query returns empty list without invoking model."""
    fake = _FakeSentenceTransformer(dim=8)
    model = EmbeddingModel(model=fake)

    assert model.embed_documents([]) == []
    assert model.embed_query("") == []
    assert model.embed_query("   ") == []
    assert fake.calls == []


def test_real_bge_small_embedding_dimensions_and_normalization() -> None:
    """Integration test verifying local BAAI/bge-small-en-v1.5 produces 384-d unit vectors."""
    model = EmbeddingModel(model_name="BAAI/bge-small-en-v1.5", batch_size=2)
    doc_vecs = model.embed_documents(["def validate_user_token(token): return True"])
    query_vec = model.embed_query("how are user tokens validated?")

    assert len(doc_vecs) == 1
    assert len(doc_vecs[0]) == 384
    assert len(query_vec) == 384

    doc_norm = math.sqrt(sum(v * v for v in doc_vecs[0]))
    query_norm = math.sqrt(sum(v * v for v in query_vec))
    assert math.isclose(doc_norm, 1.0, rel_tol=1e-4)
    assert math.isclose(query_norm, 1.0, rel_tol=1e-4)
