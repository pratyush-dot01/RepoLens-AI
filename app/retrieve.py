"""Hybrid retrieval with Reciprocal Rank Fusion (RRF) and cross-encoder reranking."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Sequence

from app.config import Settings, get_settings
from app.embeddings import EmbeddingModel
from app.index import SearchResult, search_bm25, search_dense


@lru_cache(maxsize=2)
def _load_cross_encoder(model_name: str) -> Any:
    """Load and cache a local Sentence Transformers CrossEncoder model."""
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name)


def reciprocal_rank_fusion(
    result_lists: Sequence[Sequence[SearchResult]],
    k: int = 60,
) -> list[SearchResult]:
    """Fuse multiple ranked result lists using Reciprocal Rank Fusion (RRF).

    Formula: RRF(d) = sum(1 / (k + rank(d))) where rank(d) is 1-indexed.
    """
    if k <= 0:
        raise ValueError(f"RRF constant k must be positive, got {k}.")

    fused_scores: dict[str, float] = {}
    representative: dict[str, SearchResult] = {}

    for results in result_lists:
        if not results:
            continue
        seen_in_list: set[str] = set()
        for rank, item in enumerate(results, start=1):
            if item.chunk_id in seen_in_list:
                continue
            seen_in_list.add(item.chunk_id)
            fused_scores[item.chunk_id] = fused_scores.get(item.chunk_id, 0.0) + (
                1.0 / (k + rank)
            )
            if item.chunk_id not in representative:
                representative[item.chunk_id] = item

    ranked_ids = sorted(
        fused_scores.keys(),
        key=lambda cid: (-fused_scores[cid], cid),
    )

    return [
        SearchResult(
            chunk_id=cid,
            text=representative[cid].text,
            metadata=dict(representative[cid].metadata),
            score=fused_scores[cid],
            source="rrf",
        )
        for cid in ranked_ids
    ]


class CrossEncoderReranker:
    """Reranks candidate chunks against a query using a local CrossEncoder model."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        batch_size: int = 16,
        model: Any | None = None,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = model

    def _get_model(self) -> Any:
        if self._model is None:
            self._model = _load_cross_encoder(self.model_name)
        return self._model

    def rerank(
        self,
        query: str,
        candidates: Sequence[SearchResult],
        top_k: int = 5,
    ) -> list[SearchResult]:
        """Score (query, candidate.text) pairs and return the top_k reranked results."""
        if not query or not query.strip() or not candidates or top_k <= 0:
            return []

        pairs = [(query.strip(), item.text) for item in candidates]
        scores = self._get_model().predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )

        scored = [
            SearchResult(
                chunk_id=item.chunk_id,
                text=item.text,
                metadata=dict(item.metadata),
                score=float(score),
                source="rerank",
            )
            for item, score in zip(candidates, scores)
        ]
        scored.sort(key=lambda r: (-r.score, r.chunk_id))
        return scored[:top_k]


def get_reranker(settings: Settings | None = None) -> CrossEncoderReranker:
    """Build a CrossEncoderReranker configured from application settings."""
    cfg = settings or get_settings()
    return CrossEncoderReranker(
        model_name=cfg.reranker_model_name,
        batch_size=cfg.reranker_batch_size,
    )


def retrieve_dense(
    repository_name: str,
    query: str,
    top_k: int | None = None,
    settings: Settings | None = None,
    embedder: EmbeddingModel | None = None,
) -> list[SearchResult]:
    """Retrieve top-k chunks using dense vector similarity only."""
    cfg = settings or get_settings()
    k = top_k if top_k is not None else cfg.final_top_k
    return search_dense(
        repository=repository_name,
        query=query,
        top_k=k,
        settings=cfg,
        embedder=embedder,
    )


def retrieve_bm25(
    repository_name: str,
    query: str,
    top_k: int | None = None,
    settings: Settings | None = None,
) -> list[SearchResult]:
    """Retrieve top-k chunks using BM25 keyword search only."""
    cfg = settings or get_settings()
    k = top_k if top_k is not None else cfg.final_top_k
    return search_bm25(
        repository=repository_name,
        query=query,
        top_k=k,
        settings=cfg,
    )


def retrieve_hybrid_rrf(
    repository_name: str,
    query: str,
    top_k: int | None = None,
    candidate_k: int | None = None,
    rrf_k: int | None = None,
    settings: Settings | None = None,
    embedder: EmbeddingModel | None = None,
) -> list[SearchResult]:
    """Retrieve chunks by fusing dense and BM25 rankings with RRF (without reranking)."""
    if not query or not query.strip():
        return []

    cfg = settings or get_settings()
    k = top_k if top_k is not None else cfg.final_top_k
    if k <= 0:
        return []

    fetch_k = candidate_k if candidate_k is not None else max(k, cfg.rerank_top_n)
    fusion_k = rrf_k if rrf_k is not None else cfg.rrf_k

    dense_results = search_dense(
        repository=repository_name,
        query=query,
        top_k=fetch_k,
        settings=cfg,
        embedder=embedder,
    )
    bm25_results = search_bm25(
        repository=repository_name,
        query=query,
        top_k=fetch_k,
        settings=cfg,
    )

    fused = reciprocal_rank_fusion([dense_results, bm25_results], k=fusion_k)
    return fused[:k]


def retrieve_hybrid(
    repository_name: str,
    query: str,
    top_k: int | None = None,
    settings: Settings | None = None,
    embedder: EmbeddingModel | None = None,
    reranker: CrossEncoderReranker | None = None,
) -> list[SearchResult]:
    """Run dense + BM25 retrieval, fuse with RRF, and rerank top candidates."""
    if not query or not query.strip():
        return []

    cfg = settings or get_settings()
    k = top_k if top_k is not None else cfg.final_top_k
    if k <= 0:
        return []

    rerank_pool = max(k, cfg.rerank_top_n)
    fused_candidates = retrieve_hybrid_rrf(
        repository_name=repository_name,
        query=query,
        top_k=rerank_pool,
        candidate_k=rerank_pool,
        rrf_k=cfg.rrf_k,
        settings=cfg,
        embedder=embedder,
    )
    if not fused_candidates:
        return []

    active_reranker = reranker or get_reranker(cfg)
    return active_reranker.rerank(query=query, candidates=fused_candidates, top_k=k)
