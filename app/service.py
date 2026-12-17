"""Backend service orchestration for RepoLens AI."""

from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Any

from app.agent import AgentResponse, resolve_repository_root, run_agent
from app.chunker import chunk_repository
from app.config import Settings, get_settings
from app.embeddings import EmbeddingModel
from app.index import (
    _get_chroma_client,
    _load_bm25_records,
    index_repository,
    sanitize_collection_name,
)
from app.ingest import ingest_repository, parse_github_url
from app.retrieve import CrossEncoderReranker

_LOCKS_GUARD = threading.Lock()
_REPO_LOCKS: dict[str, threading.Lock] = {}


class RepositoryNotFoundError(Exception):
    """Raised when a requested repository has not been cloned."""


class RepositoryNotIndexedError(Exception):
    """Raised when a cloned repository has not been indexed yet."""


class InvalidQuestionError(Exception):
    """Raised when a user question is empty or invalid."""


@dataclass(frozen=True)
class IndexSummary:
    """Summary returned after indexing a GitHub repository."""

    repo_id: str
    url: str
    status: str
    files_processed: int
    total_chunks: int
    embedded_chunks: int
    skipped_unchanged: int
    removed_stale: int
    collection_name: str


@dataclass(frozen=True)
class RepositoryStatus:
    """Current clone and index status of a repository."""

    repo_id: str
    cloned: bool
    indexed: bool
    dense_chunks: int
    bm25_chunks: int
    collection_name: str


def _get_repo_lock(repo_id: str) -> threading.Lock:
    """Return a per-repository lock to prevent concurrent index corruption."""
    with _LOCKS_GUARD:
        lock = _REPO_LOCKS.get(repo_id)
        if lock is None:
            lock = threading.Lock()
            _REPO_LOCKS[repo_id] = lock
        return lock


def normalize_repo_id(repo_id: str) -> str:
    """Normalize and validate a repository identifier (e.g. 'owner/repo' or 'owner__repo')."""
    if not repo_id or not repo_id.strip():
        raise ValueError("Repository ID must be non-empty.")

    cleaned = repo_id.strip().strip("/")
    if ".." in cleaned or "\\" in cleaned:
        raise ValueError(f"Unsafe repository ID: {repo_id!r}.")

    if "/" not in cleaned and "__" in cleaned:
        owner, repo = cleaned.split("__", 1)
        if owner and repo:
            return f"{owner}/{repo}"
    return cleaned


def index_repository_from_url(
    url: str,
    settings: Settings | None = None,
    embedder: EmbeddingModel | None = None,
) -> IndexSummary:
    """Validate, shallow-clone (if needed), parse, chunk, and index a GitHub repository."""
    cfg = settings or get_settings()
    owner, repo, normalized_url = parse_github_url(url)
    repo_id = f"{owner}/{repo}"

    lock = _get_repo_lock(repo_id)
    with lock:
        base_dir = cfg.repositories_dir.resolve()
        repo_path = (base_dir / f"{owner}__{repo}").resolve()
        if not repo_path.is_dir():
            result = ingest_repository(normalized_url, settings=cfg)
            repo_path = result.local_path

        chunks = chunk_repository(repo_path, repository_name=repo_id, settings=cfg)
        files_processed = len({c.metadata.file_path for c in chunks})
        stats = index_repository(
            repository=repo_id,
            chunks=chunks,
            settings=cfg,
            embedder=embedder,
        )

    return IndexSummary(
        repo_id=repo_id,
        url=normalized_url,
        status="indexed",
        files_processed=files_processed,
        total_chunks=stats.total_chunks,
        embedded_chunks=stats.embedded_chunks,
        skipped_unchanged=stats.skipped_unchanged,
        removed_stale=stats.removed_stale,
        collection_name=stats.collection_name,
    )


def get_repository_status(
    repo_id: str,
    settings: Settings | None = None,
) -> RepositoryStatus:
    """Inspect local clone, ChromaDB, and BM25 status for a repository."""
    cfg = settings or get_settings()
    canonical_id = normalize_repo_id(repo_id)

    cloned = False
    try:
        resolve_repository_root(canonical_id, cfg.repositories_dir)
        cloned = True
    except FileNotFoundError:
        cloned = False

    collection_name = sanitize_collection_name(canonical_id)
    dense_chunks = 0
    if cfg.chroma_dir.exists():
        try:
            client = _get_chroma_client(cfg.chroma_dir)
            collection = client.get_collection(name=collection_name)
            dense_chunks = int(collection.count())
        except Exception:
            dense_chunks = 0

    bm25_chunks = len(_load_bm25_records(cfg.bm25_dir, canonical_id))
    indexed = dense_chunks > 0 or bm25_chunks > 0

    return RepositoryStatus(
        repo_id=canonical_id,
        cloned=cloned,
        indexed=indexed,
        dense_chunks=dense_chunks,
        bm25_chunks=bm25_chunks,
        collection_name=collection_name,
    )


def ask_repository_question(
    repo_id: str,
    question: str,
    settings: Settings | None = None,
    llm: Any | None = None,
    embedder: EmbeddingModel | None = None,
    reranker: CrossEncoderReranker | None = None,
) -> AgentResponse:
    """Run the bounded LangGraph agent against an indexed repository."""
    if not question or not question.strip():
        raise InvalidQuestionError("Question must be a non-empty string.")

    cfg = settings or get_settings()
    status = get_repository_status(repo_id, settings=cfg)
    if not status.cloned:
        raise RepositoryNotFoundError(
            f"Repository '{status.repo_id}' has not been cloned yet."
        )
    if not status.indexed:
        raise RepositoryNotIndexedError(
            f"Repository '{status.repo_id}' is cloned but has not been indexed yet."
        )

    return run_agent(
        repository_name=status.repo_id,
        question=question.strip(),
        settings=cfg,
        llm=llm,
        embedder=embedder,
        reranker=reranker,
    )
