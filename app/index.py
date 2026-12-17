"""ChromaDB vector indexing and BM25 keyword indexing for RepoLens AI."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import logging
from pathlib import Path
import re
from typing import Any, Sequence

import chromadb
from rank_bm25 import BM25Okapi

from app.chunker import Chunk
from app.config import Settings, get_settings
from app.embeddings import EmbeddingModel, get_embedding_model

logger = logging.getLogger(__name__)

_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])|([A-Z]+)([A-Z][a-z])")
_TOKEN_SPLIT_RE = re.compile(r"[A-Za-z0-9_]+")


@dataclass(frozen=True)
class SearchResult:
    """A single ranked retrieval result from either dense or BM25 search."""

    chunk_id: str
    text: str
    metadata: dict[str, Any]
    score: float
    source: str


@dataclass(frozen=True)
class IndexStats:
    """Summary of an indexing run for a repository."""

    repository: str
    collection_name: str
    total_chunks: int
    embedded_chunks: int
    skipped_unchanged: int
    removed_stale: int


def sanitize_collection_name(repository: str) -> str:
    """Convert a repository name into a valid, deterministic ChromaDB collection name."""
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "__", repository.strip())
    cleaned = cleaned.strip("._-") or "repo"
    suffix = hashlib.sha1(repository.encode("utf-8")).hexdigest()[:8]
    prefix = f"repo_{cleaned}"
    max_prefix_len = 63 - len(suffix) - 1
    if len(prefix) > max_prefix_len:
        prefix = prefix[:max_prefix_len].rstrip("._-")
    return f"{prefix}_{suffix}"


def _content_hash(chunk: Chunk) -> str:
    """Compute a deterministic hash of chunk text and metadata for change detection."""
    payload = json.dumps(
        {"text": chunk.text, "metadata": chunk.metadata.to_dict()},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def tokenize_code_and_text(text: str) -> list[str]:
    """Tokenize source code and natural language, splitting snake_case and camelCase."""
    if not text or not text.strip():
        return []

    tokens: list[str] = []
    for raw in _TOKEN_SPLIT_RE.findall(text):
        lower_raw = raw.lower()
        split_camel = _CAMEL_BOUNDARY_RE.sub(
            lambda m: f"{m.group(1) or m.group(3)} {m.group(2) or m.group(4)}",
            raw,
        )
        sub_tokens = [
            part.lower()
            for part in split_camel.replace("_", " ").split()
            if part
        ]
        if len(sub_tokens) > 1:
            tokens.append(lower_raw)
        tokens.extend(sub_tokens)
    return tokens


def _chunk_searchable_text(chunk: Chunk) -> str:
    """Combine chunk source text with key metadata fields for BM25 indexing."""
    meta = chunk.metadata
    parts = [
        meta.symbol_name,
        meta.parent_class or "",
        meta.file_path,
        " ".join(meta.heading_hierarchy),
        chunk.text,
    ]
    return "\n".join(p for p in parts if p)


def _get_chroma_client(chroma_dir: Path) -> chromadb.ClientAPI:
    """Create a persistent local ChromaDB client."""
    chroma_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(chroma_dir))


def _bm25_index_path(bm25_dir: Path, repository: str) -> Path:
    """Return the on-disk JSON path for a repository's BM25 index."""
    return bm25_dir / f"{sanitize_collection_name(repository)}.json"


def _save_bm25_index(bm25_dir: Path, repository: str, chunks: Sequence[Chunk]) -> None:
    """Persist chunk records needed to reconstruct a repository's BM25 index."""
    bm25_dir.mkdir(parents=True, exist_ok=True)
    path = _bm25_index_path(bm25_dir, repository)
    records = [
        {
            "id": chunk.id,
            "text": chunk.text,
            "metadata": chunk.metadata.to_dict(),
            "tokens": tokenize_code_and_text(_chunk_searchable_text(chunk)),
        }
        for chunk in chunks
    ]
    path.write_text(json.dumps({"repository": repository, "records": records}), encoding="utf-8")


def _load_bm25_records(bm25_dir: Path, repository: str) -> list[dict[str, Any]]:
    """Load persisted BM25 records, returning an empty list if missing or corrupted."""
    path = _bm25_index_path(bm25_dir, repository)
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        records = data.get("records", [])
        if not isinstance(records, list):
            return []
        return records
    except (OSError, json.JSONDecodeError, TypeError) as exc:
        logger.warning("Failed to load BM25 index at %s: %s", path, exc)
        return []


def index_repository(
    repository: str,
    chunks: Sequence[Chunk],
    settings: Settings | None = None,
    embedder: EmbeddingModel | None = None,
) -> IndexStats:
    """Index repository chunks into persistent ChromaDB and BM25 storage."""
    cfg = settings or get_settings()
    collection_name = sanitize_collection_name(repository)
    client = _get_chroma_client(cfg.chroma_dir)
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine", "repository": repository},
    )

    existing = collection.get(include=["metadatas"])
    existing_ids = set(existing.get("ids") or [])
    existing_hashes = {
        cid: (meta or {}).get("content_hash")
        for cid, meta in zip(existing.get("ids") or [], existing.get("metadatas") or [])
    }

    current_ids = {chunk.id for chunk in chunks}
    stale_ids = list(existing_ids - current_ids)
    if stale_ids:
        collection.delete(ids=stale_ids)

    to_upsert: list[Chunk] = []
    skipped_unchanged = 0
    for chunk in chunks:
        c_hash = _content_hash(chunk)
        if existing_hashes.get(chunk.id) == c_hash:
            skipped_unchanged += 1
        else:
            to_upsert.append(chunk)

    if to_upsert:
        model = embedder or get_embedding_model(cfg)
        embeddings = model.embed_documents([c.text for c in to_upsert])
        metadatas = []
        for chunk in to_upsert:
            meta = chunk.metadata.to_dict()
            meta["content_hash"] = _content_hash(chunk)
            metadatas.append(meta)

        collection.upsert(
            ids=[c.id for c in to_upsert],
            documents=[c.text for c in to_upsert],
            embeddings=embeddings,
            metadatas=metadatas,
        )

    _save_bm25_index(cfg.bm25_dir, repository, chunks)

    return IndexStats(
        repository=repository,
        collection_name=collection_name,
        total_chunks=len(chunks),
        embedded_chunks=len(to_upsert),
        skipped_unchanged=skipped_unchanged,
        removed_stale=len(stale_ids),
    )


def search_dense(
    repository: str,
    query: str,
    top_k: int | None = None,
    settings: Settings | None = None,
    embedder: EmbeddingModel | None = None,
) -> list[SearchResult]:
    """Perform dense vector similarity search against a repository's ChromaDB collection."""
    if not query or not query.strip():
        return []

    cfg = settings or get_settings()
    k = top_k if top_k is not None else cfg.dense_top_k
    if k <= 0:
        return []

    client = _get_chroma_client(cfg.chroma_dir)
    collection_name = sanitize_collection_name(repository)
    try:
        collection = client.get_collection(name=collection_name)
    except Exception:
        return []

    total = collection.count()
    if total == 0:
        return []

    model = embedder or get_embedding_model(cfg)
    query_embedding = model.embed_query(query)
    if not query_embedding:
        return []

    raw = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(k, total),
        include=["documents", "metadatas", "distances"],
    )

    ids = (raw.get("ids") or [[]])[0]
    docs = (raw.get("documents") or [[]])[0]
    metas = (raw.get("metadatas") or [[]])[0]
    distances = (raw.get("distances") or [[]])[0]

    results: list[SearchResult] = []
    for cid, doc, meta, dist in zip(ids, docs, metas, distances):
        clean_meta = {key: val for key, val in (meta or {}).items() if key != "content_hash"}
        similarity = 1.0 - float(dist)
        results.append(
            SearchResult(
                chunk_id=cid,
                text=doc,
                metadata=clean_meta,
                score=similarity,
                source="dense",
            )
        )
    return results


def search_bm25(
    repository: str,
    query: str,
    top_k: int | None = None,
    settings: Settings | None = None,
) -> list[SearchResult]:
    """Perform BM25 keyword search against a repository's persisted BM25 index."""
    query_tokens = tokenize_code_and_text(query)
    if not query_tokens:
        return []

    cfg = settings or get_settings()
    k = top_k if top_k is not None else cfg.bm25_top_k
    if k <= 0:
        return []

    records = _load_bm25_records(cfg.bm25_dir, repository)
    if not records:
        return []

    corpus_tokens = [rec.get("tokens") or [] for rec in records]
    if not any(corpus_tokens):
        return []

    bm25 = BM25Okapi(corpus_tokens)
    scores = bm25.get_scores(query_tokens)
    query_token_set = set(query_tokens)

    scored_indices = [
        (idx, float(score))
        for idx, score in enumerate(scores)
        if query_token_set.intersection(corpus_tokens[idx])
    ]
    scored_indices.sort(key=lambda item: item[1], reverse=True)

    results: list[SearchResult] = []
    for idx, score in scored_indices[:k]:
        rec = records[idx]
        results.append(
            SearchResult(
                chunk_id=rec["id"],
                text=rec["text"],
                metadata=dict(rec.get("metadata") or {}),
                score=score,
                source="bm25",
            )
        )
    return results
