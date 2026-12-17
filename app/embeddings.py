"""Local Sentence Transformers embedding generation for RepoLens AI."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Sequence

from app.config import Settings, get_settings

BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


@lru_cache(maxsize=4)
def _load_sentence_transformer(model_name: str) -> Any:
    """Load and cache a local SentenceTransformer model."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


class EmbeddingModel:
    """Wrapper around a local SentenceTransformer model with BGE query support."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        batch_size: int = 32,
        query_instruction: str | None = None,
        model: Any | None = None,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        if query_instruction is None:
            self.query_instruction = (
                BGE_QUERY_INSTRUCTION if "bge" in model_name.lower() else ""
            )
        else:
            self.query_instruction = query_instruction
        self._model = model

    def _get_model(self) -> Any:
        if self._model is None:
            self._model = _load_sentence_transformer(self.model_name)
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Generate L2-normalized embeddings for a sequence of document texts."""
        if not texts:
            return []

        vectors = self._get_model().encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [[float(val) for val in row] for row in vectors]

    def embed_query(self, query: str) -> list[float]:
        """Generate an L2-normalized embedding for a retrieval query."""
        if not query or not query.strip():
            return []

        prompted = f"{self.query_instruction}{query.strip()}"
        vectors = self._get_model().encode(
            [prompted],
            batch_size=1,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [float(val) for val in vectors[0]]


def get_embedding_model(settings: Settings | None = None) -> EmbeddingModel:
    """Build an EmbeddingModel configured from application settings."""
    cfg = settings or get_settings()
    return EmbeddingModel(
        model_name=cfg.embedding_model_name,
        batch_size=cfg.embedding_batch_size,
    )
